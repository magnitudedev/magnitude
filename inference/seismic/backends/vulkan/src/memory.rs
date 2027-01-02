//! The owned block allocator (§8.2, §15.4) over the shared block core
//! (`seismic_compiler::blocks`).
//!
//! Device memory is allocated in blocks, each one `VkBuffer` with a device
//! address; an allocation is a range of a block, and its address is the
//! block's address plus the range's offset. A pool holds the blocks of one
//! ordered list of kinds, as the placement rule names them; its blocks grow
//! from 64 MiB to the block cap (min(`maxMemoryAllocationSize`,
//! `maxBufferSize`, 1 GiB)); a request of more than half the first block gets a
//! block of its own.
//! A block is freed once it holds no allocation, so released storage returns
//! to the device's memory budget: the engine reads the budget less usage as
//! its headroom, and a block kept empty would hide released storage from it.
//! Every block is charged whole to its store's own ledger entry before its
//! memory is allocated, and each allocation's range is carved from it for
//! the entry the allocation names, so a block's free space is the device's
//! own bytes ([`seismic_compiler::blocks::charge_block`]); a pool block of
//! a passable type is no larger than its heap's budget leaves.
//! Host-visible blocks are persistently mapped.
//! Every block holds at least the heaps' bytes over
//! `maxMemoryAllocationCount`, so the device's memory objects stay within
//! the count by construction, whatever allocates them.

use crate::device::Inner;
use crate::instance::Instance;
use ash::vk;
use seismic_compiler::blocks::{
    charge_block, charge_block_for, first_fit_where, largest_shared_where, takes_own_block,
    FreeRanges, PackedBlock, BLOCK_CAP_BYTES, FIRST_BLOCK_BYTES,
};
use seismic_compiler::errors::{ExecutionError, RefusalReading};
use seismic_memory::entry::{CarvableCharge, Carved, Change, Charge, Entry, Store, Wiring};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
/// Every allocation starts at least this aligned (256 bytes, matching CUDA and
/// Vulkan's spec maximum `nonCoherentAtomSize`, so independent host-shared and
/// device buffers suballocated from the same block never share a CPU/GPU cache
/// line).
const MINIMUM_ALIGNMENT: u64 = 256;
/// Practical simultaneous `VkDeviceMemory` object budget used to floor
/// `least_object` when a driver advertises a huge `maxMemoryAllocationCount`
/// (such as `u32::MAX` on AMDVLK, RADV, and Mesa ANV). Matches Vulkan's
/// guaranteed `maxMemoryAllocationCount` floor (4096) so granule pools pack
/// slabs into multi-granule blocks instead of creating tens of thousands of
/// individual `VkDeviceMemory` + `vkMapMemory` + BDA objects that exhaust
/// driver per-process handle limits or Linux `vm.max_map_count`.
///
/// On Windows WDDM, large finite-capacity pools (such as multi-thousand-granule
/// expert banks) are packed separately via `NativeAllocations::target_pool_objects`
/// (`seismic_topology::WDDM_TARGET_POOL_OBJECTS`) so they stay well under ~512
/// `dxgmms2.sys` BDA residency objects (#901) without inflating `least_object`,
/// `absent` granules, small KV/state pools, `create_block` soft padding, or
/// `vulkan_non_device_local_submit_reserve` (#961, #954).
const TARGET_MEMORY_OBJECTS: u64 = 4096;
/// Upper cap on the Windows WDDM unified multi-heap shared-heap submission
/// reserve (`unified_non_device_local_submit_reserve`), matching
/// `UNIFIED_MULTI_HEAP_DL_RESERVE_MAX` (512 MiB) so 16–32+ GiB Windows APUs
/// keep full `wddm_non_local_reserve` up to 512 MiB (#901) without stacking an
/// extra 512 MiB on top of `windows_uma_bank_reserve` (#355, #961).
const UNIFIED_MULTI_HEAP_WDDM_SHARED_RESERVE_MAX: u64 = 512 << 20;

/// The stores of the embedder's ledger a device's memory lies in, which it
/// is opened with: each memory type's (kind's), and host RAM's, which
/// staging is charged to whatever heap it is on.
#[derive(Clone)]
pub struct MemoryStores {
    pub kinds: Vec<(u32, Arc<dyn Store>)>,
    pub host: Arc<dyn Store>,
}

impl MemoryStores {
    /// The store of `kind`. The opener names a store for every kind its
    /// placements allocate in, the only kinds a pool of the device
    /// allocates in.
    fn kind(&self, kind: u32) -> &Arc<dyn Store> {
        &self
            .kinds
            .iter()
            .find(|(each, _)| *each == kind)
            .unwrap_or_else(|| panic!("the device was opened with no store for kind {kind}, which it allocates in"))
            .1
    }

    /// The store a new block of `pool` on `candidate` lies in.
    fn pool(&self, pool: &Pool, candidate: &PoolType) -> &Arc<dyn Store> {
        match pool.charged {
            Charged::Staging => &self.host,
            Charged::Kind | Charged::Arguments => self.kind(candidate.kind),
        }
    }

    /// The own entry of the store of the device's own storage: what the
    /// driver's memory for the device ([`DriverMemory`]) is charged to, on
    /// whose heaps it lies, and what the backend's own probes allocate
    /// with.
    pub(crate) fn own(&self, memory: &Memory) -> Arc<dyn Entry> {
        self.kind(memory.device_kind()).own()
    }
}

pub(crate) struct Block {
    /// The topology kind this block serves (the store/path identity).
    kind: u32,
    /// The Vulkan memory type index backing this block (may differ from
    /// `kind` when `kind` cannot back a buffer and resolved to a compatible
    /// memory type on the same heap).
    memory_type: u32,
    heap: u32,
    memory: vk::DeviceMemory,
    buffer: vk::Buffer,
    /// Device address for shader-addressable blocks; `None` for staging
    /// blocks, which are only copied by `vkCmdCopyBuffer` and do not request
    /// `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS`.
    address: Option<u64>,
    /// Usable buffer extent, distinct from the allocation's required padding.
    bytes: u64,
    allocated_bytes: u64,
    /// Base of the persistent mapping; null for unmapped memory.
    mapped: *mut u8,
    /// The ledger entry whose allocations share this block (`None` for
    /// unowned/own-charged pool blocks): ranges from different entries never
    /// share a block so releasing an ephemeral entry always empties and frees
    /// its blocks immediately.
    owner: Option<Weak<dyn Entry>>,
    dedicated: bool,
    free: Mutex<FreeRanges>,
    held: Held,
}

impl Block {
    fn belongs_to(&self, entry: Option<&Arc<dyn Entry>>) -> bool {
        match (&self.owner, entry) {
            (Some(owner), Some(entry)) => owner.upgrade().is_some_and(|o| Arc::ptr_eq(&o, entry)),
            (None, None) => true,
            _ => false,
        }
    }
}

/// What a block's memory is held as.
enum Held {
    /// Its exact bytes, charged before it was allocated: to its store's own
    /// entry for a pool's block, whose ranges are carved from it; to its
    /// allocation's entry for a block of its own ([`Memory::block`]). Freed
    /// as the block is ([`Memory::free`]), in the change that destroys it.
    Charged(CarvableCharge),
    /// The logical device's own ([`Memory::driver_block`]): uncounted among
    /// the blocks, so each reconciliation charges it as the driver's memory
    /// ([`DriverMemory`]) to every live open's own entry, like the logical
    /// device itself.
    Driver,
}

/// What a new block's memory is to be held as ([`create_block`]): charged
/// exactly in `Change`, admitted before its memory is allocated, or the
/// driver's, of these bytes, admitted by none.
enum Holding<'c> {
    Charged(&'c Change, Charge),
    /// A mandatory submission block (`Charged::Staging` / `Charged::Arguments`)
    /// drawing from the heap's pre-reserved `submit_reserve`: hard hardware
    /// minimums and driver alignment padding record via `took_more` if the
    /// ledger's `allocatable` (which excludes `submit_reserve`) is exhausted,
    /// while soft packing (`grow_soft`) remains strictly best-effort.
    Mandatory(&'c Change, Charge),
    /// A pool block whose first allocation's `bytes` are charged directly to
    /// the caller's entry (`first`, drawing on its already-committed claim)
    /// and whose uncarved remainder is charged to the store's `own` entry.
    ChargedWithFirst(&'c Change, Charge, Charge),
    Driver(u64),
}

impl Holding<'_> {
    fn bytes(&self) -> u64 {
        match self {
            Self::Charged(_, charge) | Self::Mandatory(_, charge) => charge.bytes(),
            Self::ChargedWithFirst(_, remainder, first) => {
                remainder
                    .bytes()
                    .checked_add(first.bytes())
                    .expect("carvable block bytes overflow")
            }
            Self::Driver(bytes) => *bytes,
        }
    }

    /// Take `bytes` more for mandatory hardware minimums (`hard_least_object`).
    /// Mandatory submission blocks record via `took_more` if ledger headroom is
    /// exhausted so pre-reserved `submit_reserve` allocations never deadlock.
    fn grow_hard(&mut self, bytes: u64) -> Result<(), ExecutionError> {
        if bytes == 0 {
            return Ok(());
        }
        match self {
            Self::Charged(change, charge) => charge.grow(change, bytes).map_err(ExecutionError::from),
            Self::Mandatory(change, charge) => {
                if charge.grow(change, bytes).is_err() {
                    charge.took_more(change, bytes);
                }
                Ok(())
            }
            Self::ChargedWithFirst(change, remainder, _) => {
                remainder.grow(change, bytes).map_err(ExecutionError::from)
            }
            Self::Driver(held) => {
                *held += bytes;
                Ok(())
            }
        }
    }

    /// Take `bytes` more for best-effort soft packing (`least_object`): never
    /// bypasses ledger admission even for mandatory submission blocks so
    /// submission-reserve blocks stay tightly sized when VRAM is full.
    fn grow_soft(&mut self, bytes: u64) -> Result<(), ExecutionError> {
        if bytes == 0 {
            return Ok(());
        }
        match self {
            Self::Charged(change, charge) | Self::Mandatory(change, charge) => {
                charge.grow(change, bytes).map_err(ExecutionError::from)
            }
            Self::ChargedWithFirst(change, remainder, _) => {
                remainder.grow(change, bytes).map_err(ExecutionError::from)
            }
            Self::Driver(held) => {
                *held += bytes;
                Ok(())
            }
        }
    }

    /// Charge mandatory driver alignment padding (`VkMemoryRequirements::size`
    /// beyond usable buffer bytes). When the first allocation is already
    /// admitted (`ChargedWithFirst`) or is a mandatory submission block
    /// (`Mandatory`), fall back to recording the padding on `own` rather than
    /// refusing the allocation (matching CUDA's `charge_block_for` rounding).
    fn grow_padding(&mut self, bytes: u64) -> Result<(), ExecutionError> {
        if bytes == 0 {
            return Ok(());
        }
        match self {
            Self::Charged(change, charge) => charge.grow(change, bytes).map_err(ExecutionError::from),
            Self::Mandatory(change, charge) => {
                if charge.grow(change, bytes).is_err() {
                    charge.took_more(change, bytes);
                }
                Ok(())
            }
            Self::ChargedWithFirst(change, remainder, _) => {
                if remainder.grow(change, bytes).is_err() {
                    remainder.took_more(change, bytes);
                }
                Ok(())
            }
            Self::Driver(held) => {
                *held += bytes;
                Ok(())
            }
        }
    }

    fn held(self) -> (Held, Option<Carved>) {
        match self {
            Self::Charged(_, charge) | Self::Mandatory(_, charge) => {
                (Held::Charged(charge.into_carvable()), None)
            }
            Self::ChargedWithFirst(_, remainder, first) => {
                let (carvable, carved) = remainder.into_carvable_with_first(first);
                (Held::Charged(carvable), Some(carved))
            }
            Self::Driver(_) => (Held::Driver, None),
        }
    }
}

// The mapping is plain host memory; ranges are handed out exclusively.
unsafe impl Send for Block {}
unsafe impl Sync for Block {}

impl PackedBlock for Block {
    fn bytes(&self) -> u64 {
        self.bytes
    }
    fn own(&self) -> bool {
        self.dedicated
    }
    fn take(&self, bytes: u64, alignment: u64) -> Option<u64> {
        self.ranges().take(bytes, alignment)
    }
}

impl Block {
    /// What the block adds to the blocks counted on `heaps`: what it takes
    /// of them ([`Self::heap_bytes`]) where it is charged; none where the
    /// driver's memory holds it ([`Held::Driver`]).
    fn counted_bytes(&self, heaps: &[u32]) -> u64 {
        match self.held {
            Held::Charged(_) => self.heap_bytes(heaps),
            Held::Driver => 0,
        }
    }

    /// What the block takes of `heaps`: its whole allocation, padding
    /// included, where it lies on one of them.
    fn heap_bytes(&self, heaps: &[u32]) -> u64 {
        if heaps.contains(&self.heap) {
            self.allocated_bytes
        } else {
            0
        }
    }

    /// Return a range; true when the block is entirely free afterwards.
    fn give(&self, offset: u64, bytes: u64) -> bool {
        self.ranges().give(offset, bytes)
    }

    fn ranges(&self) -> std::sync::MutexGuard<'_, FreeRanges> {
        self.free
            .lock()
            .expect("block free list lock is never poisoned")
    }

    /// Carve `bytes` for `entry` from this pool block's charge, which its
    /// store's own entry holds.
    fn carve(&self, entry: &Arc<dyn Entry>, bytes: u64) -> Carved {
        let Held::Charged(charge) = &self.held else {
            panic!("a range carved from a block the driver holds: only a pool's ranges are carved");
        };
        charge.carve(entry, bytes)
    }
}

/// The blocks of one ordered list of kinds.
pub(crate) struct Pool {
    /// The kinds it was asked for, which identify it.
    kinds: Vec<u32>,
    /// Which store its blocks lie in.
    charged: Charged,
    /// The memory types new blocks are allocated from, in order: each of
    /// these is passed over when its heap cannot hold the block, and `last`
    /// is left to the driver.
    passable: Vec<PoolType>,
    last: PoolType,
    blocks: Mutex<Vec<Arc<Block>>>,
}

/// Which store a pool's blocks lie in and whether they are mandatory
/// submission overhead drawing from `submit_reserve`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Charged {
    /// Each block's kind's store, subject to physical heap reserves.
    Kind,
    /// Mandatory shader-addressable submission argument chunks: charged to
    /// each block's kind's store and allowed to draw from the heap's
    /// pre-reserved `submit_reserve` rather than being blocked by it.
    Arguments,
    /// Host RAM's: staging is host RAM's whatever heap it is on, and may draw
    /// from the heap's pre-reserved `submit_reserve`.
    Staging,
}

impl Charged {
    /// Whether blocks of this pool need a shader device address. Staging
    /// blocks are only copied via `vkCmdCopyBuffer` and never addressed by
    /// shaders, so omitting BDA stops drivers such as RADV from pinning all
    /// staging BOs into their global BO list.
    fn shader_addressable(self) -> bool {
        match self {
            Self::Kind | Self::Arguments => true,
            Self::Staging => false,
        }
    }

    /// Whether blocks of this pool are mandatory submission infrastructure
    /// (`Charged::Staging` / `Charged::Arguments`) carved into each heap's
    /// `submit_reserve` (`non_device_local_room_at`).
    fn mandatory_submission(self) -> bool {
        matches!(self, Self::Staging | Self::Arguments)
    }
}

/// One memory type a pool allocates blocks from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PoolType {
    /// The topology kind this entry serves (used for store/path accounting).
    kind: u32,
    /// The Vulkan memory type index used for `vkAllocateMemory`.
    memory_type: u32,
    heap: u32,
    /// Host-visible and coherent: its blocks are persistently mapped.
    mapped: bool,
}

impl Pool {
    /// The memory types it allocates in, in order.
    pub(crate) fn kinds(&self) -> &[u32] {
        &self.kinds
    }

    /// Return `range` to its block. A block left without an allocation
    /// leaves the pool and is returned for the caller to free. The pool
    /// lock is held across the return, so no allocation can take a range of
    /// a block being removed.
    fn give(&self, range: &Range) -> Option<Arc<Block>> {
        let mut blocks = self.blocks.lock().expect("pool lock is never poisoned");
        if !range.block.give(range.offset, range.bytes) {
            return None;
        }
        let index = blocks
            .iter()
            .position(|block| Arc::ptr_eq(block, &range.block))
            .expect("a live range's block belongs to its pool");
        Some(blocks.remove(index))
    }
}

/// The block pools of one [`crate::Device`] open, isolated to its own
/// [`MemoryStores`] so opens sharing a logical device never share blocks or
/// charge one open's blocks to another's store.
pub(crate) struct DevicePools {
    /// The pools asked of this open so far, one per ordered list of kinds.
    pools: Mutex<Vec<Arc<Pool>>>,
    /// Host-visible staging for transfers of unmapped device storage.
    staging: Arc<Pool>,
    /// Dedicated mandatory submission pool for shader-addressable command
    /// argument chunks (`ARGUMENT_CHUNK_BYTES`), drawing from `submit_reserve`
    /// without exposing `Charged::Arguments` to general user uploads.
    arguments: Arc<Pool>,
    /// The backend's own device and upload storage, as the placement rule
    /// places them.
    device: Arc<Pool>,
    upload: Arc<Pool>,
}

impl DevicePools {
    pub(crate) fn new(memory: &Memory) -> Result<Self, String> {
        let device = Arc::new(new_pool(&memory.layout, &memory.device_kinds, Charged::Kind, memory.storage_memory_type_bits)?);
        let upload = Arc::new(new_pool(&memory.layout, &memory.upload_kinds, Charged::Kind, memory.storage_memory_type_bits)?);
        let arguments = Arc::new(new_pool(
            &memory.layout,
            &memory.upload_kinds,
            Charged::Arguments,
            memory.storage_memory_type_bits,
        )?);
        let staging = Arc::new(new_pool(&memory.layout, &[memory.staging_kind], Charged::Staging, memory.staging_memory_type_bits)?);
        Ok(Self {
            pools: Mutex::new(vec![device.clone(), upload.clone()]),
            staging,
            arguments,
            device,
            upload,
        })
    }

    /// The pool of the ordered list of memory type `kinds` for this open.
    pub(crate) fn pool(&self, memory: &Memory, kinds: &[u32]) -> Result<Arc<Pool>, ExecutionError> {
        let mut pools = self.pools.lock().expect("pools lock is never poisoned");
        if let Some(pool) = pools.iter().find(|pool| pool.kinds == kinds) {
            return Ok(pool.clone());
        }
        let pool = Arc::new(
            new_pool(&memory.layout, kinds, Charged::Kind, memory.storage_memory_type_bits)
                .map_err(ExecutionError::AllocationFailed)?,
        );
        pools.push(pool.clone());
        Ok(pool)
    }

    pub(crate) fn upload(&self) -> &Arc<Pool> {
        &self.upload
    }

    pub(crate) fn arguments(&self) -> &Arc<Pool> {
        &self.arguments
    }

    pub(crate) fn device(&self) -> &Arc<Pool> {
        &self.device
    }

    pub(crate) fn staging(&self) -> &Arc<Pool> {
        &self.staging
    }
}

pub(crate) struct Memory {
    /// The kinds the placement rule gives the backend's own device, upload
    /// and staging storage, from which each open forms its [`DevicePools`].
    device_kinds: Vec<u32>,
    upload_kinds: Vec<u32>,
    staging_kind: u32,
    /// The memory types pools are made of.
    layout: crate::MemoryLayout,
    /// `VkMemoryRequirements::memoryTypeBits` for shader-addressable storage
    /// buffers and for host staging buffers, queried once at device open via
    /// `vkGetDeviceBufferMemoryRequirements` (Vulkan 1.3 `maintenance4`).
    storage_memory_type_bits: u32,
    staging_memory_type_bits: u32,
    /// The queue families that reach each buffer: the work queue's, and the
    /// second queue's where that is a family of its own.
    families: Vec<u32>,
    /// The heaps of the device's own memory, whose usage its memory budget
    /// reads.
    device_heaps: Vec<u32>,
    /// Subset of `device_heaps` used to settle [`DriverMemory`]: equals
    /// `device_heaps` everywhere except Linux `amdgpu` unified multi-heap APUs,
    /// where Mesa RADV's non-device-local `heap[0]` reports shared/kernel-wide
    /// GTT usage rather than per-heap private allocations (#893).
    driver_heaps: Vec<u32>,
    /// Sysfs directory (`/sys/bus/pci/devices/<dom>:<bus>:<dev>.<fn>`) of a
    /// Linux `amdgpu` unified multi-heap APU exposing
    /// `mem_info_{vram,gtt}_{total,used}`, resolved once at open so live
    /// snapshots enforce system-wide kernel TTM pool and GTT headroom across
    /// all processes without double-counting RADV's 1/3:2/3 split (#492/#612/#865/#893).
    drm_sysfs_dir: Option<std::path::PathBuf>,
    /// Baseline DRM pool sample captured at open if a subsequent sysfs read
    /// fails transiently.
    drm_pool_fallback: Option<DrmPoolSample>,
    /// The non-device-local heap that discrete `Contract::Shared` host-tier
    /// pool blocks allocate from, when distinct from `device_heaps`.
    host_tier_heap: Option<u32>,
    /// Whether this physical device runs under Windows WDDM (`DeviceInfo::luid`
    /// is present on a non-CPU device).
    is_wddm: bool,
    /// Optional authoritative aggregate ceiling across `device_heaps` for a
    /// unified (`DeviceMemory::Host`) device, supplied by topology (e.g.
    /// Windows WDDM `dedicated + min(shared, host_total / 2)` so over-reported
    /// `VK_EXT_memory_budget` cannot exceed the WDDM residency cliff).
    /// `0` means uncapped.
    unified_heap_cap: AtomicU64,
    block_cap: u64,
    max_allocation: u64,
    /// Whether `VK_EXT_memory_priority` is enabled on the logical device.
    memory_priority: bool,
    /// Where heap budgets are read.
    instance: Arc<Instance>,
    physical: vk::PhysicalDevice,
    /// Bytes of every block on the heaps device storage is allocated from,
    /// pooled and blocks of their own alike, counted within each block's transition.
    device_blocks: AtomicU64,
    /// Live `allocated_bytes` of every block on each Vulkan heap, indexed by
    /// heap number. Provides lag-free accounting alongside `VK_EXT_memory_budget`
    /// (for example when unwritten GTT blocks are not yet reflected in kernel
    /// `heapUsage`).
    heap_blocks: Vec<AtomicU64>,
    /// The device memory objects that exist: every block, on every heap,
    /// pooled and of its own alike, counted as its memory is allocated and
    /// uncounted as it is freed. Every `vkAllocateMemory` and
    /// `vkFreeMemory` of the device is a block's ([`create_block`],
    /// [`destroy_block`]), so this is exactly the memory objects Seismic
    /// holds against `maxMemoryAllocationCount`.
    objects: AtomicU64,
    /// `maxMemoryAllocationCount`: "the maximum number of device memory
    /// allocations, as created by `vkAllocateMemory`, which can
    /// simultaneously exist" (`VkPhysicalDeviceLimits`). Only the
    /// application's allocations count: the driver's internal memory is
    /// outside it by definition.
    object_limit: u64,
    /// The hardware/API minimum bytes of every memory object: `heaps / object_limit`,
    /// rounded up. Enforced unconditionally in [`create_block`] so
    /// `maxMemoryAllocationCount` is respected by construction.
    hard_least_object: u64,
    /// The preferred minimum bytes of every memory object (`hard_least_object`
    /// raised to the soft `TARGET_MEMORY_OBJECTS` packing target when drivers
    /// advertise `u32::MAX`). Enforced best-effort above `hard_least_object`
    /// so tight committed stores never refuse an already-admitted allocation
    /// solely for soft packing slack.
    least_object: u64,
    /// Block transitions begun and ended: a block's creation from before
    /// its allocation until it is counted, its freeing from its uncount
    /// until after its memory is freed ([`Transition`]). A reading with as
    /// many ended as begun, and none begun across it, saw no block between
    /// the heap and its count.
    transitions_begun: AtomicU64,
    transitions_ended: AtomicU64,
    /// What a reading waiting for transitions to end parks on: each end
    /// is counted and notified under its lock, so no end is missed.
    quiet: Mutex<()>,
    ended: std::sync::Condvar,
    /// The driver's device memory beyond every block: see [`DriverMemory`].
    driver: DriverMemory,
}

/// Device memory the driver holds for the device outside every block: the
/// logical device itself, pipelines, command and query memory, shader
/// scratch, staging and second-queue objects, and the blocks it holds
/// itself (`Memory::driver_block`: the tables buffer).
///
/// It is one charge on the own entry of the device's store
/// ([`MemoryStores::own`]), settled to what the driver holds at each
/// reconciliation ([`Memory::reconcile`]), which the embedder's ledger runs
/// before each of its readings (`Device::reconcile_driver_memory`): the
/// reading counts the driver's memory as it is then, its growth and what
/// it returned alike.
///
/// A reconciliation reads the heaps' usage less every block on them less
/// the process's usage outside the device, with no block in transition (a
/// block counts within one transition from before its memory joins the
/// heap, and frees within one), so it is what the driver holds at that
/// reading ([`settle`]). Not covered: what the driver takes or returns
/// between the reconciliation and the ledger's reading (a queue submission
/// on another thread within that step).
///
/// A driver may show our own changes late (`VK_EXT_memory_budget` usage is
/// the driver's count, which may lag): a free shown late keeps the freed
/// bytes in the usage, so they stay charged as the driver's until it shows
/// them; an allocation shown late leaves the usage below the blocks we
/// hold, and the reading is deferred until it shows them: the charge stays
/// as last settled, and the grant is read against the usage our own count
/// says it will show. Either way our own change never moves what the
/// ledger reads as others'.
struct DriverMemory {
    /// The process's usage of the heaps when the device was created, before
    /// any block of it (another device's, another API's): what of the usage
    /// beyond the blocks is outside the device. Fixed; each reading takes
    /// the least of it and what lies beyond the blocks then, so that memory
    /// leaving and coming back never reads as the driver's ([`settle`]).
    baseline: u64,
    /// The usage beyond the blocks at the last reading that showed every
    /// block: what a deferred reading takes as it ([`settle`]).
    beyond: AtomicU64,
    /// Peak reconciled driver overhead (`settled.driver`) observed when
    /// `usage >= held`, so silent TTM eviction (`usage < held`) never zeroes
    /// the driver submission reserve.
    peak_driver: AtomicU64,
    /// Coherent residency state for discrete `DEVICE_LOCAL` eviction detection,
    /// updated only inside transition-quiet epochs (`unheld_snapshot`) and
    /// decremented inside `Memory::free`'s transition.
    residency: Mutex<ResidencyState>,
}

/// Coherent per-epoch residency tracker used to distinguish true `DEVICE_LOCAL`
/// eviction/demotion (WDDM Local->NonLocal spill or amdgpu TTM VRAM->GTT
/// eviction) from normal post-allocation `VK_EXT_memory_budget` counter lag.
#[derive(Clone, Copy, Debug, Default)]
struct ResidencyState {
    /// Highest `device_usage` confirmed resident on `device_heaps` up to live
    /// `device_held`, decremented in lockstep whenever `Memory::free` releases
    /// a `device_heaps` block.
    confirmed_resident: u64,
    /// Peak non-device-local driver/outside usage (`non_local_usage - non_local_held`)
    /// observed while every `device_heaps` block was locally resident
    /// (`device_usage >= device_held`), absorbing normal command-buffer and
    /// descriptor-pool overhead on the shared/GTT heap.
    non_local_beyond: u64,
    /// Edge-trigger state for eviction warning / recovery info logging.
    eviction_active: bool,
}

/// Minimum confirmed residency loss on `device_heaps` (`confirmed_resident -
/// device_usage`) treated as active VRAM eviction rather than page-granularity
/// counter jitter (16 MiB).
const LOCAL_EVICTION_THRESHOLD: u64 = 16 << 20;

/// Minimum cross-heap spill (`min(device_held - device_usage, non_local_spill)`)
/// treated as active VRAM eviction when newly allocated `DEVICE_LOCAL` blocks
/// are placed directly into shared/GTT memory before ever being observed in
/// `confirmed_resident` (64 MiB).
const CROSS_HEAP_EVICTION_THRESHOLD: u64 = 64 << 20;

/// Detected `DEVICE_LOCAL` eviction on one coherent `unheld_snapshot` epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LocalEviction {
    /// Confirmed evicted bytes (`max(cross_heap_spill, lost_residency)`).
    bytes: u64,
    /// True when eviction exceeds `LOCAL_EVICTION_THRESHOLD` (for previously
    /// resident VRAM) or `CROSS_HEAP_EVICTION_THRESHOLD` (for cross-heap spill),
    /// meaning local VRAM is actively overcommitted and free room is 0.
    active: bool,
}

/// One reading of the device heaps, settled ([`settle`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settled {
    /// The usage beyond the blocks the reading stands for.
    beyond: u64,
    /// What of it is the driver's: beyond the process's usage outside the
    /// device.
    pub(crate) driver: u64,
    /// Bytes of our blocks the usage does not show yet (a driver showing an
    /// allocation late): the reading is deferred by them.
    unshown: u64,
}

/// Settle a reading of the device heaps' `usage` with `held` bytes of
/// blocks on them, against the process's usage outside the device at its
/// creation (`baseline`) and the usage beyond the blocks the last reading
/// that showed every block found (`last_beyond`).
///
/// - A usage that shows every block (`usage >= held`) stands: what lies
///   beyond the blocks is the outside usage, up to the baseline, and the
///   driver's past it. Outside usage that fell below the baseline is read
///   again at the next reading, so it can rise back to it without reading
///   as the driver's; past the baseline it reads as the driver's: charged
///   as ours, never as others'.
/// - A usage below the blocks is a driver that has not shown an allocation
///   of ours yet: the reading is deferred, standing for the last one that
///   showed every block, with the bytes it does not show yet.
fn settle(usage: u64, held: u64, baseline: u64, last_beyond: u64) -> Settled {
    match usage.checked_sub(held) {
        Some(beyond) => Settled { beyond, driver: beyond - baseline.min(beyond), unshown: 0 },
        None => Settled {
            beyond: last_beyond,
            driver: last_beyond - baseline.min(last_beyond),
            unshown: held + last_beyond - usage,
        },
    }
}

thread_local! {
    /// The block transitions this thread has open: none may be while it
    /// reconciles, which would wait on its own.
    static OPEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// A block's transition ([`Memory::transition`]), ended when it drops, on
/// the thread that opened it (`OPEN` counts per thread), so it is not Send.
struct Transition<'a>(&'a Memory, std::marker::PhantomData<*const ()>);

impl Drop for Transition<'_> {
    fn drop(&mut self) {
        OPEN.with(|open| open.set(open.get() - 1));
        let _quiet = self.0.quiet.lock().expect("transitions lock is never poisoned");
        self.0.transitions_ended.fetch_add(1, Ordering::SeqCst);
        self.0.ended.notify_all();
    }
}

/// The bytes of `layout`'s usable heaps together (excluding protected-only or
/// otherwise unusable heaps that cannot back ordinary buffers).
fn heap_bytes(layout: &crate::MemoryLayout) -> Result<u64, String> {
    layout
        .heaps
        .iter()
        .enumerate()
        .filter(|(index, _)| layout.heap_usable(*index))
        .try_fold(0u64, |sum, (_, heap)| sum.checked_add(heap.bytes))
        .ok_or_else(|| "the device's heaps' bytes overflow".to_owned())
}

/// The least bytes of each memory object of the device `info` describes:
/// at least its heaps over `maxMemoryAllocationCount` (so the hardware/API
/// limit is respected by construction) and at least its heaps over
/// [`TARGET_MEMORY_OBJECTS`] capped by [`FIRST_BLOCK_BYTES`] and the device's
/// block cap so granule pools pack slabs into multi-granule blocks rather than
/// creating tens of thousands of individual `VkDeviceMemory` objects. What
/// discovery reports (`seismic_topology::VulkanReport::least_object`) and the
/// device's blocks are at least.
pub(crate) fn least_object(info: &crate::DeviceInfo) -> Result<u64, String> {
    let object_limit = info.limits.max_memory_allocations;
    if object_limit == 0 {
        return Err("the device allows no memory object".to_owned());
    }
    let heaps = heap_bytes(&info.memory)?;
    let block_cap = info.limits.max_allocation_bytes.min(BLOCK_CAP_BYTES);
    Ok(least_object_bytes(heaps, object_limit, block_cap))
}

/// Pure calculation for [`least_object`]: respects both the device's declared
/// `object_limit` (`heaps / object_limit`) and the practical simultaneous
/// object budget (`(heaps / 4096).min(64 MiB)`), bounded by `block_cap`.
///
/// Large finite-capacity pools on Windows WDDM pack separately via
/// `NativeAllocations::target_pool_objects` (`WDDM_TARGET_POOL_OBJECTS`) so
/// `least_object` itself never inflates small pools, `absent` granules,
/// `Estimate::block_unit()`, or `vulkan_non_device_local_submit_reserve`
/// (#961, #954).
fn least_object_bytes(heaps: u64, object_limit: u64, block_cap: u64) -> u64 {
    let hard_least = heaps.div_ceil(object_limit);
    let target_least = heaps
        .div_ceil(TARGET_MEMORY_OBJECTS)
        .min(FIRST_BLOCK_BYTES)
        .min(block_cap);
    hard_least.max(target_least)
}

/// Coherent per-epoch headroom across a Vulkan device's `device_heaps`,
/// computed once from one transition-quiet [`ReconcileSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReconcileHeadroom {
    /// Total admissible room across `device_heaps` after deducting per-heap
    /// overcommit (`usage > limit`), `submit_reserve` on non-device-local
    /// heaps, `unshown_beyond`, `additional_driver_reserve`, and local
    /// eviction.
    pub left: u64,
    /// Admissible room on `DEVICE_LOCAL` heaps in `device_heaps` alone.
    /// On 2-heap unified APUs (`heap1` device-local + `heap0` host-visible),
    /// this bounds how much of an OS-unmanaged BIOS/VGM carve-out is still
    /// free without double-counting host-visible `heap0` (already in OS RAM).
    pub device_local_left: u64,
    /// Largest single-heap admissible room across `device_heaps` (bounded by
    /// `left`). A single block larger than `max_block_left` cannot fit on any
    /// heap even if `left >= block_size`.
    pub max_block_left: u64,
}

impl Memory {
    /// The first kind of the backend's own device storage: the kind of the
    /// store whose own entry the device's own memory is charged to.
    pub(crate) fn device_kind(&self) -> u32 {
        self.device_kinds[0]
    }

    /// The backend's own device and upload storage, on the kinds the
    /// placement rule gives them, and staging on `info.allocation`'s type.
    pub(crate) fn new(
        info: &crate::DeviceInfo,
        device: &ash::Device,
        instance: Arc<Instance>,
        physical: vk::PhysicalDevice,
        budgets_before: &[crate::HeapBudget],
        unified_heap_cap: Option<u64>,
    ) -> Result<Self, String> {
        let layout = &info.memory;
        let families: Vec<u32> = std::iter::once(info.queue_family)
            .chain(info.side_family.filter(|&family| family != info.queue_family))
            .collect();
        let storage_memory_type_bits = buffer_memory_type_bits(device, &families, true);
        let staging_memory_type_bits = buffer_memory_type_bits(device, &families, false);
        let staging_kind = select_staging_kind(layout, &info.allocation.host, staging_memory_type_bits)
            .ok_or("no host staging memory type can back a staging buffer")?;
        let kinds = crate::topology::kinds(info);
        let placed = |contract| {
            let placed_kinds = seismic_topology::place(&kinds, info.device_type.memory_is_host(), contract);
            let resolved = resolve_pool_types(layout, &placed_kinds, storage_memory_type_bits)?;
            Ok::<Vec<u32>, String>(resolved.into_iter().map(|pt| pt.kind).collect())
        };
        let (device_kinds, upload_kinds) = (
            placed(seismic_topology::Contract::DeviceOnly)?,
            placed(seismic_topology::Contract::Upload)?,
        );
        let device_heaps = select_storage_device_heaps(
            layout,
            &info.allocation.device_heaps,
            storage_memory_type_bits,
        );
        let host_tier_heap = seismic_topology::place(
            &kinds,
            info.device_type.memory_is_host(),
            seismic_topology::Contract::Shared,
        )
        .into_iter()
        .find_map(|kind| pool_type(layout, kind, storage_memory_type_bits).ok())
        .map(|pt| pt.heap)
        .filter(|heap| !device_heaps.contains(heap) && !layout.heaps[*heap as usize].device_local);
        let _ = new_pool(layout, &[staging_kind], Charged::Staging, staging_memory_type_bits)?;
        let (heaps, object_limit) = (heap_bytes(layout)?, info.limits.max_memory_allocations);
        let hard_least_object = heaps.div_ceil(object_limit);
        let least_object = least_object(info)?;
        let block_cap = info.limits.max_allocation_bytes.min(BLOCK_CAP_BYTES);
        if least_object > block_cap {
            return Err(format!(
                "the device's {heaps} heap bytes over its {object_limit} memory objects need objects of {least_object} bytes, beyond its {block_cap}-byte blocks"
            ));
        }
        let heap_blocks = (0..layout.heaps.len()).map(|_| AtomicU64::new(0)).collect();
        let initial_budgets = crate::device::heap_budgets(&instance, physical);
        let initial_non_local_beyond: u64 = layout
            .heaps
            .iter()
            .enumerate()
            .filter(|(i, h)| !h.device_local && layout.heap_usable(*i))
            .map(|(i, _)| initial_budgets[i].usage)
            .sum();
        let (drm_sysfs_dir, drm_pool_fallback) =
            if info.device_type.memory_is_host() && device_heaps.len() > 1 {
                find_linux_drm_sysfs(info.pci)
            } else {
                (None, None)
            };
        let is_unified_multi_heap = host_tier_heap.is_none() && device_heaps.len() > 1;
        let driver_heaps: Vec<u32> = if is_unified_multi_heap && drm_sysfs_dir.is_some() {
            let dl: Vec<u32> = device_heaps
                .iter()
                .copied()
                .filter(|&heap| layout.heaps[heap as usize].device_local)
                .collect();
            if dl.is_empty() {
                device_heaps.clone()
            } else {
                dl
            }
        } else {
            device_heaps.clone()
        };
        let baseline: u64 = driver_heaps
            .iter()
            .map(|&heap| budgets_before.get(heap as usize).map_or(0, |b| b.usage))
            .sum();
        let memory = Self {
            device_kinds,
            upload_kinds,
            staging_kind,
            layout: layout.clone(),
            storage_memory_type_bits,
            staging_memory_type_bits,
            families,
            device_heaps,
            driver_heaps,
            drm_sysfs_dir,
            drm_pool_fallback,
            host_tier_heap,
            is_wddm: info.device_type != crate::DeviceType::Cpu && info.luid.is_some(),
            unified_heap_cap: AtomicU64::new(unified_heap_cap.unwrap_or(0)),
            block_cap,
            max_allocation: info.limits.max_allocation_bytes,
            memory_priority: info.memory_priority,
            instance,
            physical,
            device_blocks: AtomicU64::new(0),
            heap_blocks,
            objects: AtomicU64::new(0),
            object_limit,
            hard_least_object,
            least_object,
            transitions_begun: AtomicU64::new(0),
            transitions_ended: AtomicU64::new(0),
            quiet: Mutex::new(()),
            ended: std::sync::Condvar::new(),
            driver: DriverMemory {
                baseline,
                beyond: AtomicU64::new(baseline),
                peak_driver: AtomicU64::new(0),
                residency: Mutex::new(ResidencyState {
                    confirmed_resident: 0,
                    non_local_beyond: initial_non_local_beyond,
                    eviction_active: false,
                }),
            },
        };
        tracing::info!(
            device = %info.name,
            memory_is_host = info.device_type.memory_is_host(),
            max_memory_allocations = object_limit,
            least_object,
            block_cap,
            max_allocation = info.limits.max_allocation_bytes,
            unified_heap_cap = memory.unified_heap_cap(),
            heaps = %memory.format_heaps(&initial_budgets),
            "opened Vulkan memory allocator",
        );
        Ok(memory)
    }

    /// The authoritative topology-bounded aggregate unified heap cap across
    /// `device_heaps`, or `None` when uncapped.
    pub(crate) fn unified_heap_cap(&self) -> Option<u64> {
        let cap = self.unified_heap_cap.load(Ordering::Relaxed);
        (cap > 0).then_some(cap)
    }

    /// Tighten the authoritative unified heap cap when a subsequent open of
    /// a shared logical device supplies a topology-bounded ceiling.
    pub(crate) fn tighten_unified_heap_cap(&self, cap: u64) {
        if cap == 0 {
            return;
        }
        let _ = self.unified_heap_cap.fetch_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |current| {
                let next = if current == 0 { cap } else { current.min(cap) };
                (next != current).then_some(next)
            },
        );
    }

    /// Begin a block's transition: until it drops, no reconciliation reads.
    fn transition(&self) -> Transition<'_> {
        OPEN.with(|open| open.set(open.get() + 1));
        self.transitions_begun.fetch_add(1, Ordering::SeqCst);
        Transition(self, std::marker::PhantomData)
    }

    /// Count `block`, its memory allocated: one memory object, and its
    /// bytes on the device heaps within its creation's transition.
    fn count(&self, block: &Block) {
        self.objects.fetch_add(1, Ordering::SeqCst);
        self.device_blocks.fetch_add(block.counted_bytes(&self.device_heaps), Ordering::SeqCst);
        self.heap_blocks[block.heap as usize].fetch_add(block.allocated_bytes, Ordering::SeqCst);
    }

    /// Free `block` (no allocation is in it) and uncount it, within one
    /// transition.
    pub(crate) fn free(&self, device: &ash::Device, block: &Block) {
        // The memory's destruction and the free of its bytes are one change.
        let charged = match &block.held {
            Held::Charged(charge) => Some((charge.entry().change(), charge)),
            Held::Driver => None,
        };
        let _transition = self.transition();
        let freed_device = block.counted_bytes(&self.device_heaps);
        self.device_blocks.fetch_sub(freed_device, Ordering::SeqCst);
        if freed_device > 0 {
            let mut residency = self
                .driver
                .residency
                .lock()
                .expect("residency lock poisoned");
            residency.confirmed_resident = residency.confirmed_resident.saturating_sub(freed_device);
        }
        self.heap_blocks[block.heap as usize].fetch_sub(block.allocated_bytes, Ordering::SeqCst);
        destroy_block(device, block);
        self.objects.fetch_sub(1, Ordering::SeqCst);
        if let Some((change, charge)) = charged {
            charge.release(&change);
        }
    }

    /// The device memory objects Seismic holds now: every block.
    pub(crate) fn objects(&self) -> u64 {
        self.objects.load(Ordering::SeqCst)
    }

    /// The device's limit on simultaneous memory allocations.
    pub(crate) fn object_limit(&self) -> u64 {
        self.object_limit
    }

    /// Detach the cached `VkInstance` if a Vulkan memory call observed
    /// `VK_ERROR_DEVICE_LOST` so subsequent opens never reuse a pre-TDR
    /// poisoned instance.
    pub(crate) fn invalidate_instance(&self) {
        crate::instance::invalidate(&self.instance);
    }

    /// Reconcile the driver's memory ([`DriverMemory`]): read the blocks and
    /// the heaps' usage with no block in transition ([`Self::unheld`]), and
    /// settle its charge on `driver` to the driver's part of the usage
    /// ([`settle`]), never refused (the driver already took it). The new
    /// charge is taken before the old one is freed, so the entry never
    /// shows less than the driver holds. The grant is the heaps' budget less
    /// their usage, less what of our blocks the usage does not show yet.
    /// Takes no lock a block's creation or freeing holds, so it runs from
    /// anywhere but inside a transition.
    pub(crate) fn reconcile_headroom(
        &self,
        driver: &Arc<dyn Entry>,
        driver_charge: &Mutex<Option<Charge>>,
    ) -> ReconcileHeadroom {
        assert_eq!(OPEN.with(std::cell::Cell::get), 0, "a reconciliation inside a block transition");
        let snap = self.unheld_snapshot();
        let mut charge = driver_charge.lock().expect("driver charge lock poisoned");
        if charge.as_ref().map_or(0, Charge::bytes) != snap.settled.driver {
            // Memory the driver took that no call of ours made: a change of
            // its own, with no effect of ours beside it, ended before the
            // sample is stamped.
            let change = driver.change();
            *charge = (snap.settled.driver > 0).then(|| Charge::took(&change, driver, snap.settled.driver, Wiring::Pageable));
        }
        self.headroom_from_snapshot(&snap)
    }

    /// Read-only live headroom across `device_heaps` from one coherent
    /// transition-quiet snapshot (without mutating `driver_charge`), sharing
    /// the exact single-owner heap math with [`Self::reconcile_headroom`].
    pub(crate) fn heap_headroom(&self) -> ReconcileHeadroom {
        assert_eq!(OPEN.with(std::cell::Cell::get), 0, "a headroom read inside a block transition");
        let snap = self.unheld_snapshot();
        self.headroom_from_snapshot(&snap)
    }

    fn sample_drm_pool(&self) -> Option<DrmPoolSample> {
        self.drm_sysfs_dir
            .as_deref()
            .and_then(read_linux_drm_pool)
            .or(self.drm_pool_fallback)
    }

    fn headroom_from_snapshot(&self, snap: &ReconcileSnapshot) -> ReconcileHeadroom {
        let submit_reserve = self.non_device_local_submit_reserve();
        // `device_local_heap_room` already floors `usage` at `tracked_usage`
        // (`snap.driver_held`), so only the non-block portion (`snap.settled.beyond`)
        // of `snap.settled.unshown` remains to deduct when `usage < held`.
        // Reading `snap.heap_held`, `snap.driver_held`, `snap.driver_usage`, and
        // `snap.drm_pool` from the same transition-quiet epoch as `snap.budgets`/
        // `snap.settled` prevents a concurrent block release from double-subtracting
        // freed bytes.
        let unshown_beyond = unshown_beyond_bytes(snap.settled, snap.driver_held, snap.driver_usage);
        let additional_driver = self.device_local_additional_driver_reserve(snap.settled.driver);
        reconcile_heaps_headroom(
            &self.device_heaps,
            &self.layout.heaps,
            &snap.budgets,
            &snap.heap_held,
            submit_reserve,
            self.is_unified_multi_heap(),
            self.is_wddm,
            self.device_local_bytes(),
            self.least_object,
            snap.drm_pool,
            self.unified_heap_cap(),
            unshown_beyond,
            additional_driver,
            snap.local_eviction,
        )
    }

    /// Whether this device is a multi-heap unified APU (`host_tier_heap.is_none()`
    /// and `device_heaps.len() > 1`, e.g. Vega 11 / Radeon 780M / Strix Halo
    /// exposing a `DEVICE_LOCAL` heap paired with a sibling non-local heap).
    fn is_unified_multi_heap(&self) -> bool {
        self.host_tier_heap.is_none() && self.device_heaps.len() > 1
    }

    /// Submission and driver headroom reserved on a `DEVICE_LOCAL` heap:
    /// zero on discrete GPUs (whose staging/upload/command buffers live on
    /// `host_tier_heap`), and bounded via the single-owner
    /// [`seismic_topology::unified_multi_heap_device_local_reserve`] on
    /// multi-heap unified APUs so `DEVICE_LOCAL` never packs to ~99.9% and
    /// starves `amdgpu_cs_ioctl` (#615).
    fn device_local_submit_reserve(&self, heap_size: u64, reported_budget: u64) -> u64 {
        unified_device_local_submit_reserve(
            self.is_unified_multi_heap(),
            heap_size,
            reported_budget,
            self.device_local_bytes(),
            self.least_object,
        )
    }

    /// Additional reconciled driver headroom (`peak_driver - live_driver`) kept
    /// free on discrete `DEVICE_LOCAL` heaps and multi-heap unified APU
    /// `DEVICE_LOCAL` heaps so elastic caches do not expand into transient
    /// driver-overhead dips and trigger silent TTM eviction or `amdgpu_cs_ioctl`
    /// OOM (#615). Live driver usage is already accounted for in
    /// `max(heap_usage, tracked)` (or `unshown_beyond`), and host staging/upload
    /// lives on the separate non-device-local heap (`non_device_local_block_room`),
    /// so neither is double-counted here.
    fn device_local_additional_driver_reserve(&self, live_driver: u64) -> u64 {
        if self.host_tier_heap.is_none() && !self.is_unified_multi_heap() {
            return 0;
        }
        self.driver
            .peak_driver
            .load(Ordering::SeqCst)
            .saturating_sub(live_driver)
    }

    /// Admissible headroom on `candidate`'s heap for a new block of `pool`,
    /// derived from one coherent transition-quiet [`ReconcileSnapshot`] so
    /// physical hard admission never mixes `heap_budgets` with mismatched live
    /// per-heap or aggregate counters. Mandatory submission pools
    /// (`Charged::Staging` and `Charged::Arguments`) may draw from the heap's
    /// submission reserve; storage pools (`Charged::Kind`) respect the physical
    /// heap reserve on both `passable` and `last` candidates.
    fn candidate_block_room(
        &self,
        pool: &Pool,
        candidate: &PoolType,
        snap: &ReconcileSnapshot,
    ) -> u64 {
        let heap_index = candidate.heap as usize;
        let heap = snap.budgets[heap_index];
        if pool.charged.mandatory_submission() {
            let heap_size = self.layout.heaps[heap_index].bytes;
            let effective_budget = if heap.budget > 0 {
                heap.budget.min(heap_size)
            } else {
                heap_size
            };
            if !self.layout.heaps[heap_index].device_local && self.is_unified_multi_heap() {
                if let Some(drm) = snap.drm_pool.filter(|d| d.gtt_total > 0) {
                    return drm
                        .gtt_total
                        .saturating_sub(drm.gtt_used.max(snap.heap_held[heap_index]));
                }
                if heap.usage > heap_size {
                    let sibling_dl_raw_free: u64 = self
                        .device_heaps
                        .iter()
                        .copied()
                        .filter(|&h| self.layout.heaps[h as usize].device_local)
                        .map(|h| {
                            let idx = h as usize;
                            let size = self.layout.heaps[idx].bytes;
                            let b = snap.budgets[idx];
                            let eff = if b.budget > 0 { b.budget.min(size) } else { size };
                            eff.saturating_sub(b.usage.max(snap.heap_held[idx]))
                        })
                        .sum();
                    return effective_budget
                        .saturating_sub(snap.heap_held[heap_index])
                        .min(sibling_dl_raw_free);
                }
            }
            return effective_budget.saturating_sub(heap.usage);
        }
        let room = self
            .non_device_local_block_room_in(candidate.heap, snap)
            .unwrap_or_else(|| {
                let reserve = self.device_local_submit_reserve(
                    self.layout.heaps[heap_index].bytes,
                    heap.budget,
                );
                let base_room = device_local_heap_room(
                    self.layout.heaps[heap_index].bytes,
                    heap.budget,
                    heap.usage,
                    snap.heap_held[heap_index],
                    reserve,
                );
                let unshown_beyond =
                    unshown_beyond_bytes(snap.settled, snap.driver_held, snap.driver_usage);
                let room = base_room
                    .saturating_sub(unshown_beyond)
                    .saturating_sub(self.device_local_additional_driver_reserve(snap.settled.driver));
                apply_local_eviction(room, snap.local_eviction)
            });
        let mut room = room;
        if self.device_heaps.contains(&candidate.heap) {
            if let Some((agg_room, _, _)) = drm_pool_room(
                snap.drm_pool,
                &self.device_heaps,
                &snap.heap_held,
                self.device_local_bytes(),
                self.least_object,
            ) {
                room = room.min(agg_room);
            }
            if let Some((cap_room, _)) = unified_heap_cap_room(
                self.unified_heap_cap(),
                &self.device_heaps,
                &snap.budgets,
                &snap.heap_held,
            ) {
                room = room.min(cap_room);
            }
        }
        room
    }

    /// The heaps' budgets, and the reading of the device heaps' usage
    /// settled against the blocks ([`settle`]), read with no block in
    /// transition. A transition in flight, or one begun across the reading,
    /// parks it until transitions end and it reads again.
    pub(crate) fn unheld(&self) -> (Vec<crate::HeapBudget>, Settled) {
        let snap = self.unheld_snapshot();
        (snap.budgets, snap.settled)
    }

    /// Coherent transition-quiet snapshot of `heap_budgets`, `device_blocks`,
    /// per-heap `heap_blocks`, and `Settled` from one `transitions_begun` epoch.
    fn unheld_snapshot(&self) -> ReconcileSnapshot {
        loop {
            {
                let mut quiet = self.quiet.lock().expect("transitions lock is never poisoned");
                while self.transitions_begun.load(Ordering::SeqCst) != self.transitions_ended.load(Ordering::SeqCst) {
                    quiet = self.ended.wait(quiet).expect("transitions lock is never poisoned");
                }
            }
            let begun = self.transitions_begun.load(Ordering::SeqCst);
            if begun != self.transitions_ended.load(Ordering::SeqCst) {
                continue;
            }
            let device_held = self.device_blocks.load(Ordering::SeqCst);
            let heap_held: Vec<u64> = self
                .heap_blocks
                .iter()
                .map(|b| b.load(Ordering::SeqCst))
                .collect();
            let budgets = crate::device::heap_budgets(&self.instance, self.physical);
            let drm_pool = self.sample_drm_pool();
            let mut residency = self
                .driver
                .residency
                .lock()
                .expect("residency lock poisoned");
            if self.transitions_begun.load(Ordering::SeqCst) == begun {
                let (driver_usage, driver_held) = driver_settle_inputs(
                    &self.driver_heaps,
                    &self.layout.heaps,
                    &budgets,
                    &heap_held,
                    self.is_unified_multi_heap(),
                );
                let settled = settle(
                    driver_usage,
                    driver_held,
                    self.driver.baseline,
                    self.driver.beyond.load(Ordering::SeqCst),
                );
                if settled.unshown == 0 {
                    self.driver.beyond.store(settled.beyond, Ordering::SeqCst);
                    self.driver.peak_driver.fetch_max(settled.driver, Ordering::SeqCst);
                }
                let usage = self.device_heaps.iter().map(|&heap| budgets[heap as usize].usage).sum::<u64>();
                let has_non_local = self.host_tier_heap.is_some();
                let (non_local_held, non_local_usage) = if has_non_local {
                    self.layout
                        .heaps
                        .iter()
                        .enumerate()
                        .filter(|(i, h)| !h.device_local && self.layout.heap_usable(*i))
                        .fold((0u64, 0u64), |(held_acc, usage_acc), (i, _)| {
                            (
                                held_acc.saturating_add(heap_held[i]),
                                usage_acc.saturating_add(budgets[i].usage),
                            )
                        })
                } else {
                    (0, 0)
                };
                residency.confirmed_resident = residency
                    .confirmed_resident
                    .min(device_held)
                    .max(usage.min(device_held));
                if usage >= device_held {
                    residency.non_local_beyond = residency
                        .non_local_beyond
                        .max(non_local_usage.saturating_sub(non_local_held));
                }
                let local_eviction = detect_local_eviction(
                    has_non_local,
                    device_held,
                    usage,
                    residency.confirmed_resident,
                    non_local_held,
                    non_local_usage,
                    residency.non_local_beyond,
                );
                let prev_active = residency.eviction_active;
                residency.eviction_active = local_eviction.active;
                let confirmed_resident = residency.confirmed_resident;
                let non_local_beyond = residency.non_local_beyond;
                drop(residency);
                if local_eviction.active && !prev_active {
                    let device_budget: u64 = self
                        .device_heaps
                        .iter()
                        .map(|&heap| budgets[heap as usize].budget)
                        .sum();
                    tracing::warn!(
                        device_held,
                        device_usage = usage,
                        device_budget,
                        confirmed_resident,
                        non_local_held,
                        non_local_usage,
                        non_local_beyond,
                        evicted = local_eviction.bytes,
                        "Vulkan DEVICE_LOCAL eviction detected; reporting 0 free VRAM to trigger bank shrink"
                    );
                } else if !local_eviction.active && prev_active {
                    tracing::info!(
                        device_held,
                        device_usage = usage,
                        non_local_held,
                        non_local_usage,
                        "Vulkan DEVICE_LOCAL residency recovered after eviction"
                    );
                }
                return ReconcileSnapshot {
                    budgets,
                    drm_pool,
                    settled,
                    driver_held,
                    driver_usage,
                    heap_held,
                    local_eviction,
                };
            }
        }
    }

    /// `VK_EXT_memory_budget` of the heaps device storage is allocated from,
    /// bounded by any topology-supplied unified heap cap.
    pub(crate) fn memory_budget(&self) -> crate::MemoryBudget {
        let mut mb = crate::device::memory_budget(&self.instance, self.physical, &self.device_heaps);
        if let Some(cap) = self.unified_heap_cap() {
            mb.heap_budget_bytes = mb.heap_budget_bytes.min(cap);
        }
        mb
    }

    /// A range of `bytes` of `pool`, on a block of its own where it takes
    /// one (`takes_own_block`), kept on its store's own entry (argument
    /// chunks, staging) until the device is destroyed.
    pub(crate) fn allocate(
        &self,
        device: &ash::Device,
        pool: &Arc<Pool>,
        bytes: u64,
        alignment: u64,
        stores: &MemoryStores,
    ) -> Result<Range, ExecutionError> {
        let (range, carved) = self.allocate_inner(device, pool, bytes, alignment, stores, None)?;
        debug_assert!(carved.is_none());
        Ok(range)
    }

    /// A range of `bytes` of `pool` charged to `entry`: carved from an
    /// existing shared block when one fits, or charged directly to `entry`
    /// (`charge_block_for`) when opening a new block so an already-committed
    /// claim is never double-charged against the store's own entry.
    pub(crate) fn allocate_for(
        &self,
        device: &ash::Device,
        pool: &Arc<Pool>,
        bytes: u64,
        alignment: u64,
        stores: &MemoryStores,
        entry: &Arc<dyn Entry>,
    ) -> Result<(Range, Carved), ExecutionError> {
        let (range, carved) = self.allocate_inner(device, pool, bytes, alignment, stores, Some(entry))?;
        Ok((range, carved.expect("an entry-backed allocation always returns a carved charge")))
    }

    fn allocate_inner(
        &self,
        device: &ash::Device,
        pool: &Arc<Pool>,
        bytes: u64,
        alignment: u64,
        stores: &MemoryStores,
        entry: Option<&Arc<dyn Entry>>,
    ) -> Result<(Range, Option<Carved>), ExecutionError> {
        if bytes > self.max_allocation {
            return Err(ExecutionError::AllocationCapacity {
                required: bytes.into(),
                available: self.max_allocation,
            });
        }
        let bytes = bytes.max(1);
        let alignment = alignment.max(MINIMUM_ALIGNMENT);
        let mut blocks = pool.blocks.lock().expect("pool lock is never poisoned");
        let found = first_fit_where(&blocks, bytes, alignment, |block| block.belongs_to(entry))
            .map(|(index, offset)| (blocks[index].clone(), offset));
        let (block, offset, carved) = match found {
            Some((block, offset)) => {
                let carved = entry.map(|entry| block.carve(entry, bytes));
                (block, offset, carved)
            }
            None => {
                let largest = largest_shared_where(&blocks, |block| block.belongs_to(entry));
                let (block, carved) =
                    self.create(device, pool, largest, bytes, stores, entry)?;
                let offset = block
                    .take(bytes, alignment)
                    .expect("a new block holds its first allocation");
                blocks.push(block.clone());
                (block, offset, carved)
            }
        };
        Ok((
            Range {
                pool: Some(pool.clone()),
                block,
                offset,
                bytes,
            },
            carved,
        ))
    }

    /// A new block of `pool` for an allocation of `bytes`, sized by its heaps'
    /// budgets as the driver reports them now. When `entry` is `Some`, the
    /// first allocation's `bytes` are charged directly to `entry`
    /// ([`seismic_compiler::blocks::charge_block_for`]) and only the uncarved
    /// remainder is charged to the store's own entry; otherwise the whole block
    /// is charged to the store's own entry
    /// ([`seismic_compiler::blocks::charge_block`]). A passable type is passed
    /// over when its heap's budget cannot hold the allocation or its heap
    /// refuses the block, and a non-dedicated block holds only the allocation
    /// where its heap's budget cannot hold the grown slab (including on
    /// `pool.last`).
    fn create(
        &self,
        device: &ash::Device,
        pool: &Pool,
        largest: Option<u64>,
        bytes: u64,
        stores: &MemoryStores,
        entry: Option<&Arc<dyn Entry>>,
    ) -> Result<(Arc<Block>, Option<Carved>), ExecutionError> {
        // Take the coherent transition-quiet snapshot BEFORE acquiring `change`
        // so `unheld_snapshot()` never blocks while holding a ledger `Change`.
        let snap = self.unheld_snapshot();
        // Each charge, the memory its block takes and the record of it are
        // one change.
        let change = stores.pool(pool, &pool.last).own().change();
        let dedicated = takes_own_block(bytes, self.block_cap);
        let shader_addressable = pool.charged.shader_addressable();
        // The hard minimum a new block of the allocation must hold.
        let least = bytes.max(self.hard_least_object);
        let mandatory_submission = pool.charged.mandatory_submission();
        let charge = |candidate: &PoolType, room: u64| -> Result<Holding<'_>, ExecutionError> {
            let own = stores.pool(pool, candidate).own();
            match entry {
                Some(entry) => {
                    let (mut remainder, first) = charge_block_for(
                        &change,
                        &own,
                        entry,
                        largest,
                        self.block_cap,
                        bytes,
                        1,
                    )?;
                    let total = remainder.bytes() + first.bytes();
                    let trim = trim_for_room(total, least, room, dedicated);
                    if trim > 0 {
                        remainder.shrink(&change, trim);
                    }
                    Ok(Holding::ChargedWithFirst(&change, remainder, first))
                }
                None => charge_pool_block_unowned(
                    &change,
                    &own,
                    largest,
                    self.block_cap,
                    bytes,
                    least,
                    room,
                    dedicated,
                    mandatory_submission,
                ),
            }
        };
        for (idx, candidate) in pool.passable.iter().enumerate() {
            let room = self.candidate_block_room(pool, candidate, &snap);
            if least > room {
                continue;
            }
            let holding = match charge(candidate, room) {
                Ok(holding) => holding,
                Err(error) if error.capacity_refusal().is_some() => {
                    let cand_store = stores.pool(pool, candidate);
                    let any_distinct_remaining = pool.passable[idx + 1..]
                        .iter()
                        .chain(std::iter::once(&pool.last))
                        .any(|other| !Arc::ptr_eq(cand_store, stores.pool(pool, other)));
                    if !should_fallback_on_charge_refusal(any_distinct_remaining) {
                        let error = self.tag_heap_refusal(candidate.heap, error);
                        self.log_terminal_refusal("pool_block", *candidate, least, &snap.budgets, &error);
                        return Err(error);
                    }
                    continue;
                }
                Err(error) => return Err(error),
            };
            match create_block(
                self,
                device,
                *candidate,
                dedicated,
                shader_addressable,
                entry.map(Arc::downgrade),
                holding,
            ) {
                Ok(created) => return Ok(created),
                Err(error) if !should_fallback_on_block_error(&error) => {
                    if error.capacity_refusal().is_some() {
                        let fresh = crate::device::heap_budgets(&self.instance, self.physical);
                        self.log_terminal_refusal("pool_block", *candidate, least, &fresh, &error);
                    }
                    return Err(error);
                }
                Err(error) => {
                    tracing::warn!(
                        heap = candidate.heap,
                        memory_type = candidate.memory_type,
                        required = least,
                        room,
                        error = %error,
                        "vulkan pool_block passable heap allocation failed; falling back to next candidate"
                    );
                }
            }
        }
        let room = self.candidate_block_room(pool, &pool.last, &snap);
        let non_local = if mandatory_submission || self.layout.heaps[pool.last.heap as usize].device_local {
            None
        } else {
            self.non_device_local_room_in(pool.last.heap, &snap)
                .map(|non_local| (pool.last.heap, non_local))
        };
        if let Err(error) = admit_last_pool_candidate(least, room, non_local, mandatory_submission) {
            self.log_terminal_refusal("pool_block", pool.last, least, &snap.budgets, &error);
            return Err(error);
        }
        let holding = match charge(&pool.last, room) {
            Ok(holding) => holding,
            Err(error) => {
                let error = self.tag_heap_refusal(pool.last.heap, error);
                if error.capacity_refusal().is_some() {
                    self.log_terminal_refusal("pool_block", pool.last, least, &snap.budgets, &error);
                }
                return Err(error);
            }
        };
        match create_block(
            self,
            device,
            pool.last,
            dedicated,
            shader_addressable,
            entry.map(Arc::downgrade),
            holding,
        ) {
            Ok(created) => Ok(created),
            Err(error) => {
                let error = self.tag_heap_refusal(pool.last.heap, error);
                if error.capacity_refusal().is_some() {
                    let fresh = crate::device::heap_budgets(&self.instance, self.physical);
                    self.log_terminal_refusal("pool_block", pool.last, least, &fresh, &error);
                }
                Err(error)
            }
        }
    }

    /// Format per-heap size, budget, usage, and tracked block bytes for
    /// open and terminal-refusal diagnostics.
    fn format_heaps(&self, budgets: &[crate::HeapBudget]) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        for (index, heap) in self.layout.heaps.iter().enumerate() {
            if index > 0 {
                out.push_str(", ");
            }
            let reported = budgets.get(index).copied().unwrap_or(crate::HeapBudget { budget: 0, usage: 0 });
            let tracked = self.heap_blocks[index].load(Ordering::SeqCst);
            let _ = write!(
                out,
                "heap[{index}](dl={}, size={}, budget={}, usage={}, tracked={})",
                heap.device_local, heap.bytes, reported.budget, reported.usage, tracked
            );
        }
        out
    }

    fn log_terminal_refusal(
        &self,
        purpose: &str,
        pool: PoolType,
        required: u64,
        budgets: &[crate::HeapBudget],
        error: &ExecutionError,
    ) {
        tracing::warn!(
            purpose,
            kind = pool.kind,
            memory_type = pool.memory_type,
            heap = pool.heap,
            device_local = self.layout.heaps[pool.heap as usize].device_local,
            required,
            objects = self.objects(),
            object_limit = self.object_limit,
            least_object = self.least_object,
            heaps = %self.format_heaps(budgets),
            reason = %error,
            "Vulkan allocation refused",
        );
    }

    /// Available bytes on `heap` when evaluating a passable candidate (a heap
    /// with a fallback kind behind it): uses the submission-headroom guard for
    /// non-device-local heaps and lag-free `budget - max(usage, tracked)` for
    /// device-local heaps so spill skips a full carve-out heap without
    /// hammering `vkAllocateMemory`.
    fn passable_heap_room_in(&self, heap: u32, snap: &ReconcileSnapshot) -> u64 {
        let room = if let Some(room) = self.non_device_local_room_in(heap, snap) {
            room.available
        } else {
            let heap_index = heap as usize;
            let reported = snap.budgets[heap_index];
            let tracked = snap.heap_held[heap_index];
            let reserve = self.device_local_submit_reserve(self.layout.heaps[heap_index].bytes, reported.budget);
            passable_device_local_block_room(
                self.layout.heaps[heap_index].bytes,
                reported.budget,
                reported.usage,
                tracked,
                reserve,
            )
        };
        let mut room = room;
        if self.device_heaps.contains(&heap) {
            if let Some((agg_room, _, _)) = drm_pool_room(
                snap.drm_pool,
                &self.device_heaps,
                &snap.heap_held,
                self.device_local_bytes(),
                self.least_object,
            ) {
                room = room.min(agg_room);
            }
            if let Some((cap_room, _)) = unified_heap_cap_room(
                self.unified_heap_cap(),
                &self.device_heaps,
                &snap.budgets,
                &snap.heap_held,
            ) {
                room = room.min(cap_room);
            }
        }
        room
    }

    /// Live headroom details for additional dedicated pool blocks on any
    /// non-device-local (GTT / Windows shared) heap — on both discrete and
    /// integrated devices — keeping unallocated command-submission headroom
    /// free so pool slabs never exhaust the shared heap required by
    /// `vkQueueSubmit2` (#322, #865, #893). `None` for device-local heaps.
    fn non_device_local_room_with_context(
        &self,
        heap: u32,
        budgets: &[crate::HeapBudget],
        heap_held: &[u64],
        drm_pool: Option<DrmPoolSample>,
    ) -> Option<NonDeviceLocalRoom> {
        let heap_index = heap as usize;
        if self.layout.heaps[heap_index].device_local {
            return None;
        }
        let dl_avail = if self.is_unified_multi_heap() && drm_pool.is_none() {
            unified_device_local_avail(
                &self.device_heaps,
                &self.layout.heaps,
                budgets,
                heap_held,
                self.device_local_bytes(),
                self.least_object,
            )
        } else {
            0
        };
        let (room, _) = unified_non_device_local_room(
            self.is_unified_multi_heap(),
            self.is_wddm,
            self.layout.heaps[heap_index].bytes,
            budgets[heap_index],
            heap_held[heap_index],
            self.device_local_bytes(),
            self.least_object,
            self.non_device_local_submit_reserve(),
            drm_pool,
            dl_avail,
        );
        Some(room)
    }

    fn non_device_local_room_in(
        &self,
        heap: u32,
        snap: &ReconcileSnapshot,
    ) -> Option<NonDeviceLocalRoom> {
        self.non_device_local_room_with_context(heap, &snap.budgets, &snap.heap_held, snap.drm_pool)
    }

    fn non_device_local_block_room_in(&self, heap: u32, snap: &ReconcileSnapshot) -> Option<u64> {
        self.non_device_local_room_in(heap, snap)
            .map(|room| room.available)
    }

    fn device_local_bytes(&self) -> u64 {
        self.layout.device_local_bytes()
    }

    fn non_device_local_submit_reserve(&self) -> u64 {
        seismic_topology::vulkan_non_device_local_submit_reserve(
            self.device_local_bytes(),
            self.least_object,
        )
    }

    /// Live headroom `(available, excess)` for host-tier pool blocks on a
    /// discrete device's non-device-local (GTT / WDDM shared) heap, or `None`
    /// when the device has no separate non-device-local host-tier heap.
    ///
    /// Uses the single-owner [`seismic_topology::discrete_host_aperture_reserve`]
    /// so Windows WDDM Vulkan reserves the exact same WDDM non-local headroom
    /// as WDDM CUDA and `MemoryBudget`, while Linux discrete Vulkan reserves
    /// `vulkan_non_device_local_submit_reserve`.
    pub(crate) fn host_tier_room(&self) -> Option<(u64, u64)> {
        let heap = self.host_tier_heap?;
        let heap_index = heap as usize;
        if self.layout.heaps[heap_index].device_local {
            return None;
        }
        let budgets = crate::device::heap_budgets(&self.instance, self.physical);
        let reported = budgets[heap_index];
        let heap_size = self.layout.heaps[heap_index].bytes;
        let effective_budget = if reported.budget > 0 {
            reported.budget.min(heap_size)
        } else {
            heap_size
        };
        let tracked = self.heap_blocks[heap_index].load(Ordering::SeqCst);
        let reserve = seismic_topology::discrete_host_aperture_reserve(
            self.is_wddm,
            effective_budget,
            self.device_local_bytes(),
            Some(self.least_object),
        );
        let room = non_device_local_room(
            heap_size,
            reported.budget,
            reported.usage,
            tracked,
            reserve,
        );
        Some((room.available, room.excess))
    }

    /// Whether `heap` is a non-device-local heap distinct from `device_heaps`
    /// (i.e. a discrete GPU's host/shared heap, not VRAM or a unified GPU's
    /// shared device heap).
    pub(crate) fn is_host_only_heap(&self, heap: u32) -> bool {
        !self.device_heaps.contains(&heap)
            && !self.layout.heaps[heap as usize].device_local
    }

    /// Reading for a `VK_ERROR_OUT_OF_DEVICE_MEMORY` refusal targeting `heap`:
    /// reports `RefusalReading::HeapReserve` for non-device-local heaps (never
    /// misreporting `device_heaps` VRAM) and `RefusalReading::HeapBudget` over
    /// `device_heaps` for `DEVICE_LOCAL` heaps.
    pub(crate) fn heap_refusal_reading(&self, heap: u32) -> RefusalReading {
        let budgets = crate::device::heap_budgets(&self.instance, self.physical);
        let held: Vec<u64> = self
            .heap_blocks
            .iter()
            .map(|b| b.load(Ordering::SeqCst))
            .collect();
        let drm_pool = self.sample_drm_pool();
        if let Some(room) = self.non_device_local_room_with_context(heap, &budgets, &held, drm_pool)
        {
            RefusalReading::HeapReserve {
                heap,
                budget: room.effective_budget,
                usage: room.effective_usage,
                reserve: room.submit_reserve,
            }
        } else {
            let budget = self.memory_budget();
            RefusalReading::HeapBudget {
                budget: budget.heap_budget_bytes,
                usage: budget.heap_usage_bytes,
            }
        }
    }

    /// Preserve store identity for a bare `AllocationCapacity` refusal on a
    /// discrete GPU's host-only heap so executor callers attribute it to
    /// `ResourceKind::HostStaging` rather than `ResourceKind::DeviceMemory`.
    fn tag_heap_refusal(&self, heap: u32, error: ExecutionError) -> ExecutionError {
        if !self.is_host_only_heap(heap) {
            return error;
        }
        match error {
            ExecutionError::AllocationCapacity { required, .. } => ExecutionError::DeviceRefused {
                required: u64::try_from(&required).unwrap_or(u64::MAX),
                reading: RefusalReading::Host,
            },
            other => other,
        }
    }

    /// A block of its own of `bytes` on the first kind of `kinds` that admits
    /// it, charged exactly to `entry` before its memory is allocated, and
    /// freed when its range drops (`Device::allocate_block_kinds`, which
    /// zeroes it). Passable kinds whose heap lacks headroom are skipped
    /// directly without hammering `vkAllocateMemory`; terminal refusals are
    /// logged with per-heap and object-count diagnostics.
    pub(crate) fn block_kinds(
        &self,
        device: &ash::Device,
        kinds: &[u32],
        bytes: u64,
        entry: &Arc<dyn Entry>,
    ) -> Result<Range, ExecutionError> {
        if kinds.is_empty() {
            return Err(ExecutionError::AllocationFailed(
                "Vulkan allocates no block with no kinds".to_owned(),
            ));
        }
        let resolved = resolve_pool_types(&self.layout, kinds, self.storage_memory_type_bits)
            .map_err(ExecutionError::AllocationFailed)?;
        let (&last, passable) = resolved.split_last().expect("resolve_pool_types returns non-empty on Ok");
        let bytes = self.own_block_bytes(bytes)?;
        let required = bytes.max(self.hard_least_object);
        let snap = self.unheld_snapshot();

        for &pool in passable {
            let room = self.passable_heap_room_in(pool.heap, &snap);
            if required > room {
                continue;
            }
            let change = entry.change();
            let charge = match Charge::take(&change, entry, bytes, Wiring::Pageable) {
                Ok(charge) => charge,
                // Every candidate in `block_kinds` charges the exact same caller
                // `entry` for `bytes`: retrying `last` (e.g. non-device-local
                // `heap[0]`) cannot succeed and would misattribute the refusal.
                Err(refused) => {
                    let error = self.tag_heap_refusal(pool.heap, ExecutionError::from(refused));
                    self.log_terminal_refusal("granule_block", pool, required, &snap.budgets, &error);
                    return Err(error);
                }
            };
            match create_block(
                self,
                device,
                pool,
                true,
                true,
                Some(Arc::downgrade(entry)),
                Holding::Charged(&change, charge),
            ) {
                Ok((block, carved)) => {
                    debug_assert!(carved.is_none());
                    return Ok(Range { pool: None, block, offset: 0, bytes });
                }
                Err(error) if !should_fallback_on_block_error(&error) => {
                    if error.capacity_refusal().is_some() {
                        let fresh = crate::device::heap_budgets(&self.instance, self.physical);
                        self.log_terminal_refusal("granule_block", pool, required, &fresh, &error);
                    }
                    return Err(error);
                }
                Err(error) => {
                    tracing::warn!(
                        heap = pool.heap,
                        memory_type = pool.memory_type,
                        required,
                        room,
                        error = %error,
                        "vulkan granule_block passable heap allocation failed; falling back to next candidate"
                    );
                    continue;
                }
            }
        }

        let pool = last;
        if let Some(room) = self.non_device_local_room_in(pool.heap, &snap) {
            if required > room.available {
                let error = ExecutionError::DeviceRefused {
                    required,
                    reading: RefusalReading::HeapReserve {
                        heap: pool.heap,
                        budget: room.effective_budget,
                        usage: room.effective_usage,
                        reserve: room.submit_reserve,
                    },
                };
                self.log_terminal_refusal("granule_block", pool, required, &snap.budgets, &error);
                return Err(error);
            }
        } else if self.is_unified_multi_heap() {
            let idx = pool.heap as usize;
            let heap_size = self.layout.heaps[idx].bytes;
            let reported = snap.budgets[idx];
            let tracked = snap.heap_held[idx];
            let reserve = self.device_local_submit_reserve(heap_size, reported.budget);
            let avail = device_local_heap_room(heap_size, reported.budget, reported.usage, tracked, reserve);
            if required > avail {
                let effective_budget = if reported.budget > 0 {
                    reported.budget.min(heap_size)
                } else {
                    heap_size
                };
                let effective_usage = reported.usage.max(tracked);
                let error = ExecutionError::DeviceRefused {
                    required,
                    reading: RefusalReading::HeapReserve {
                        heap: pool.heap,
                        budget: effective_budget,
                        usage: effective_usage,
                        reserve,
                    },
                };
                self.log_terminal_refusal("granule_block", pool, required, &snap.budgets, &error);
                return Err(error);
            }
        }
        if self.device_heaps.contains(&pool.heap) {
            if let Some(drm) = snap.drm_pool {
                if let Some((agg_room, agg_usage, agg_reserve)) = drm_pool_room(
                    Some(drm),
                    &self.device_heaps,
                    &snap.heap_held,
                    self.device_local_bytes(),
                    self.least_object,
                ) {
                    if required > agg_room {
                        let error = ExecutionError::DeviceRefused {
                            required,
                            reading: RefusalReading::HeapReserve {
                                heap: pool.heap,
                                budget: drm.total_bytes(),
                                usage: agg_usage,
                                reserve: agg_reserve,
                            },
                        };
                        self.log_terminal_refusal("granule_block", pool, required, &snap.budgets, &error);
                        return Err(error);
                    }
                }
            }
            if let Some(cap) = self.unified_heap_cap() {
                if let Some((cap_room, cap_usage)) = unified_heap_cap_room(
                    Some(cap),
                    &self.device_heaps,
                    &snap.budgets,
                    &snap.heap_held,
                ) {
                    if required > cap_room {
                        let error = ExecutionError::DeviceRefused {
                            required,
                            reading: RefusalReading::HeapBudget {
                                budget: cap,
                                usage: cap_usage,
                            },
                        };
                        self.log_terminal_refusal("granule_block", pool, required, &snap.budgets, &error);
                        return Err(error);
                    }
                }
            }
        }
        // The charge, the memory and the record of it are one change.
        let change = entry.change();
        let charge = match Charge::take(&change, entry, bytes, Wiring::Pageable) {
            Ok(charge) => charge,
            Err(refused) => {
                let error = self.tag_heap_refusal(pool.heap, ExecutionError::from(refused));
                self.log_terminal_refusal("granule_block", pool, required, &snap.budgets, &error);
                return Err(error);
            }
        };
        let (block, carved) = match create_block(
            self,
            device,
            pool,
            true,
            true,
            Some(Arc::downgrade(entry)),
            Holding::Charged(&change, charge),
        ) {
            Ok(created) => created,
            Err(error) => {
                let error = self.tag_heap_refusal(pool.heap, error);
                if error.capacity_refusal().is_some() {
                    let fresh = crate::device::heap_budgets(&self.instance, self.physical);
                    self.log_terminal_refusal("granule_block", pool, required, &fresh, &error);
                }
                return Err(error);
            }
        };
        debug_assert!(carved.is_none());
        Ok(Range { pool: None, block, offset: 0, bytes })
    }

    /// A block of its own of `bytes` of memory type `kind` that the logical
    /// device itself holds, as it holds its pipelines: charged to no entry
    /// and admitted by no ledger, its memory counted as the driver's
    /// ([`Held::Driver`]), freed when its range is released.
    pub(crate) fn driver_block(&self, device: &ash::Device, kind: u32, bytes: u64) -> Result<Range, ExecutionError> {
        let bytes = self.own_block_bytes(bytes)?;
        let pool = self.resolve_block_kind(kind)?;
        let (block, carved) = create_block(self, device, pool, true, true, None, Holding::Driver(bytes))?;
        debug_assert!(carved.is_none());
        Ok(Range { pool: None, block, offset: 0, bytes })
    }

    /// The bytes, as whole words (which a fill zeroes, `vkCmdFillBuffer`),
    /// checked against `max_allocation`.
    fn own_block_bytes(&self, bytes: u64) -> Result<u64, ExecutionError> {
        let bytes = bytes.max(1).next_multiple_of(4);
        if bytes > self.max_allocation {
            return Err(ExecutionError::AllocationCapacity {
                required: bytes.into(),
                available: self.max_allocation,
            });
        }
        Ok(bytes)
    }

    /// Resolve a block's topology `kind` to its `PoolType`.
    fn resolve_block_kind(&self, kind: u32) -> Result<PoolType, ExecutionError> {
        if kind as usize >= self.layout.types.len() {
            return Err(ExecutionError::AllocationFailed(format!("Vulkan allocates no block of kind {kind}")));
        }
        pool_type(&self.layout, kind, self.storage_memory_type_bits)
            .map_err(ExecutionError::AllocationFailed)
    }

    /// Return `range` to its block, and free the block once it holds no
    /// allocation: at once for a block of its own.
    pub(crate) fn release(&self, device: &ash::Device, range: &Range) {
        match &range.pool {
            Some(pool) => {
                if let Some(block) = pool.give(range) {
                    self.free(device, &block);
                }
            }
            None => self.free(device, &range.block),
        }
    }

    /// Assert that every block was released before the logical device is destroyed.
    pub(crate) fn destroy(&self, _device: &ash::Device) {
        debug_assert_eq!(self.objects(), 0, "every Vulkan block is freed before the logical device");
    }
}

fn memory_type_allowed(allowed_bits: u32, memory_type: u32) -> bool {
    1u32.checked_shl(memory_type)
        .is_some_and(|bit| allowed_bits & bit != 0)
}

/// First usable mappable host memory type in `candidates` allowed by
/// `staging_memory_type_bits`.
fn select_staging_kind(
    layout: &crate::MemoryLayout,
    candidates: &[u32],
    staging_memory_type_bits: u32,
) -> Option<u32> {
    candidates.iter().copied().find(|&kind| {
        layout
            .types
            .get(kind as usize)
            .is_some_and(crate::MemoryType::mappable)
            && memory_type_allowed(staging_memory_type_bits, kind)
    })
}

/// Filter statically chosen `device_heaps` to heaps that have at least one
/// usable memory type permitted by `storage_memory_type_bits` (falling back to
/// `device_heaps` if none matched).
fn select_storage_device_heaps(
    layout: &crate::MemoryLayout,
    device_heaps: &[u32],
    storage_memory_type_bits: u32,
) -> Vec<u32> {
    let filtered: Vec<u32> = device_heaps
        .iter()
        .copied()
        .filter(|&heap| layout.heap_supports_bits(heap as usize, storage_memory_type_bits))
        .collect();
    if filtered.is_empty() {
        device_heaps.to_vec()
    } else {
        filtered
    }
}

/// Resolve topology `kind` to a usable Vulkan `memoryTypeIndex` allowed by
/// `allowed_bits` on the same heap.
///
/// Some drivers (e.g. Mesa ANV on Intel Battlemage / Arc Pro B70) expose a
/// compressed `DEVICE_LOCAL` memory type at index 0 whose `VkMemoryPropertyFlags`
/// match uncompressed `DEVICE_LOCAL` memory on the same heap, but whose bit is
/// clear in `VkMemoryRequirements::memoryTypeBits` for storage buffers. Keeping
/// `kind` as the topology/ledger identity while resolving `memory_type` on the
/// same heap preserves exact store/budget accounting and avoids failing open.
///
/// Unusable memory types (`PROTECTED`, `LAZILY_ALLOCATED`,
/// `DEVICE_COHERENT_AMD`, `DEVICE_UNCACHED_AMD`) are always rejected even if a
/// driver reports their bit set in `allowed_bits`.
fn resolve_memory_type(
    layout: &crate::MemoryLayout,
    kind: u32,
    allowed_bits: u32,
) -> Result<u32, String> {
    let Some(requested) = layout.types.get(kind as usize).copied() else {
        return Err(format!("memory type {kind} is outside the device's {} types", layout.types.len()));
    };
    if !requested.usable {
        return Err(format!(
            "memory type {kind} on heap {} is unusable for unprotected buffers",
            requested.heap
        ));
    }
    if memory_type_allowed(allowed_bits, kind) {
        return Ok(kind);
    }
    // Exact property match on the same heap (e.g. uncompressed sibling of a
    // compressed DEVICE_LOCAL type).
    if let Some(index) = layout.types.iter().enumerate().find_map(|(i, ty)| {
        let mt = i as u32;
        (ty.usable
            && memory_type_allowed(allowed_bits, mt)
            && ty.heap == requested.heap
            && ty.device_local == requested.device_local
            && ty.mappable() == requested.mappable()
            && ty.host_cached == requested.host_cached)
            .then_some(mt)
    }) {
        return Ok(index);
    }
    // Compatible superset on the same heap: never downgrade device locality,
    // mappability, or cached host reads, and never pick an unusable type.
    if let Some(index) = layout.types.iter().enumerate().find_map(|(i, ty)| {
        let mt = i as u32;
        let locality_ok = !requested.device_local || ty.device_local;
        let reach_ok = !requested.mappable()
            || (ty.mappable() && (!requested.host_cached || ty.host_cached));
        (ty.usable
            && memory_type_allowed(allowed_bits, mt)
            && ty.heap == requested.heap
            && locality_ok
            && reach_ok)
            .then_some(mt)
    }) {
        return Ok(index);
    }
    Err(format!(
        "memory type {kind} on heap {} cannot back a buffer (allowed bits {allowed_bits:#x})",
        requested.heap
    ))
}

/// The memory type `kind` of `layout`, resolved against `allowed_bits`, as a
/// pool allocates from it.
fn pool_type(layout: &crate::MemoryLayout, kind: u32, allowed_bits: u32) -> Result<PoolType, String> {
    let memory_type = resolve_memory_type(layout, kind, allowed_bits)?;
    let reported = layout.types[memory_type as usize];
    Ok(PoolType {
        kind,
        memory_type,
        heap: reported.heap,
        mapped: reported.mappable(),
    })
}

/// Resolve ordered candidate topology `kinds` against `allowed_bits`.
///
/// Each in-range candidate resolves to a usable allowed memory type on its own
/// heap via [`pool_type`]. Candidates on heaps with no memory type permitted by
/// `allowed_bits` (for example a special-purpose heap whose bits are all clear
/// in `VkMemoryRequirements::memoryTypeBits`, Issue #670) are dropped as long
/// as at least one candidate resolves; if none resolves, the first resolution
/// error is returned so single-kind or all-incompatible requests still fail
/// cleanly without crossing heaps. Out-of-range kinds fail immediately.
fn resolve_pool_types(
    layout: &crate::MemoryLayout,
    kinds: &[u32],
    allowed_bits: u32,
) -> Result<Vec<PoolType>, String> {
    if kinds.is_empty() {
        return Err("no memory type for the storage".to_owned());
    }
    let mut resolved = Vec::with_capacity(kinds.len());
    let mut first_error = None;
    for &kind in kinds {
        if kind as usize >= layout.types.len() {
            return Err(format!(
                "memory type {kind} is outside the device's {} types",
                layout.types.len()
            ));
        }
        match pool_type(layout, kind, allowed_bits) {
            Ok(pt) => resolved.push(pt),
            Err(error) => {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
    }
    if resolved.is_empty() {
        Err(first_error.unwrap_or_else(|| "no memory type for the storage".to_owned()))
    } else {
        Ok(resolved)
    }
}

/// An empty pool of memory types `kinds`, in order, charged as `charged`.
fn new_pool(
    layout: &crate::MemoryLayout,
    kinds: &[u32],
    charged: Charged,
    allowed_bits: u32,
) -> Result<Pool, String> {
    let resolved = resolve_pool_types(layout, kinds, allowed_bits)?;
    let (&last, passable) = resolved.split_last().expect("resolve_pool_types returns non-empty on Ok");
    Ok(Pool {
        kinds: kinds.to_vec(),
        charged,
        passable: passable.to_vec(),
        last,
        blocks: Mutex::new(Vec::new()),
    })
}

fn destroy_block(device: &ash::Device, block: &Block) {
    unsafe {
        device.destroy_buffer(block.buffer, None);
        device.free_memory(block.memory, None);
    }
}

/// Snapshot of a non-device-local heap's headroom under its submission reserve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NonDeviceLocalRoom {
    effective_budget: u64,
    effective_usage: u64,
    submit_reserve: u64,
    available: u64,
    excess: u64,
}

/// Compute the non-device-local headroom reserved for unallocated future
/// submission objects: double-buffered staging, upload slab, and bounded
/// command-buffer / descriptor-pool margin (never double-counting already
/// allocated driver memory that is already inside `heapUsage` or on VRAM).
#[cfg(test)]
fn submit_reserve_bytes(staging_bytes: u64, upload_bytes: u64, command_bytes: u64) -> u64 {
    staging_bytes
        .saturating_add(upload_bytes)
        .saturating_add(command_bytes)
}

/// Whether a ledger capacity refusal on a passable (preferred) pool candidate
/// should fall through to remaining candidates: only when at least one
/// remaining candidate charges a distinct ledger store (e.g. a discrete GPU
/// spilling from VRAM to host RAM). On unified APUs where `passable` and
/// `last` charge the exact same ledger store, retrying `last` cannot succeed
/// and would misattribute the refusal to non-device-local `heap[0]`.
fn should_fallback_on_charge_refusal(any_distinct_remaining: bool) -> bool {
    any_distinct_remaining
}

/// Whether a block allocation failure on a passable (preferred) candidate
/// should fall through to a later fallback candidate (such as non-device-local
/// `heap[0]`): only for device-side capacity refusals (`VK_ERROR_OUT_OF_DEVICE_MEMORY`,
/// heap budget/reserve). Never fall through on `RefusalReading::Host`
/// (`VK_ERROR_OUT_OF_HOST_MEMORY` / `ERROR_MEMORY_MAP_FAILED`) or non-capacity
/// errors, because retrying a host-backed fallback heap when host memory or
/// Windows virtual commit is already exhausted only worsens host OOM.
fn should_fallback_on_block_error(error: &ExecutionError) -> bool {
    error.capacity_refusal().is_some()
        && !matches!(
            error,
            ExecutionError::DeviceRefused {
                reading: RefusalReading::Host,
                ..
            }
        )
}

/// Charge a new pool block without a caller-owned entry (`entry == None`).
/// For mandatory submission pools (`Charged::Staging` / `Charged::Arguments`),
/// when the ledger's `allocatable` (which already excludes `submit_reserve`)
/// refuses the charge while the physical heap still has `least <= room` inside
/// its submission reserve, record the exact `least` bytes on `own` via
/// [`Charge::took`] so mid-submit argument/staging slabs never deadlock on the
/// reserve carved out for them.
#[allow(clippy::too_many_arguments)]
fn charge_pool_block_unowned<'c>(
    change: &'c Change,
    own: &Arc<dyn Entry>,
    largest: Option<u64>,
    block_cap: u64,
    bytes: u64,
    least: u64,
    room: u64,
    dedicated: bool,
    mandatory_submission: bool,
) -> Result<Holding<'c>, ExecutionError> {
    let mut charged = match charge_block(change, own, largest, block_cap, bytes, 1) {
        Ok(charged) => charged,
        Err(error)
            if mandatory_submission && error.capacity_refusal().is_some() && least <= room =>
        {
            Charge::took(change, own, least, Wiring::Pageable)
        }
        Err(error) => return Err(error),
    };
    let trim = trim_for_room(charged.bytes(), least, room, dedicated);
    if trim > 0 {
        charged.shrink(change, trim);
    }
    if mandatory_submission {
        Ok(Holding::Mandatory(change, charged))
    } else {
        Ok(Holding::Charged(change, charged))
    }
}

/// Gate opening a new block on `pool.last`: non-mandatory storage pools enforce
/// `least <= room` consistently with `pool.passable` (so a single-type pool
/// never bypasses the physical heap reserve), while mandatory submission pools
/// (`Charged::Staging` / `Charged::Arguments`, `mandatory_submission == true`)
/// may draw from `submit_reserve` and proceed to the driver.
/// Non-device-local refusals emit [`RefusalReading::HeapReserve`] (matching
/// [`Memory::block_kinds`]) so callers preserve heap/store identity and never
/// misattribute shared-heap exhaustion to `DEVICE_LOCAL` VRAM.
fn admit_last_pool_candidate(
    least: u64,
    room: u64,
    non_local: Option<(u32, NonDeviceLocalRoom)>,
    mandatory_submission: bool,
) -> Result<(), ExecutionError> {
    if !mandatory_submission && least > room {
        return Err(match non_local {
            Some((heap, non_local)) => ExecutionError::DeviceRefused {
                required: least,
                reading: RefusalReading::HeapReserve {
                    heap,
                    budget: non_local.effective_budget,
                    usage: non_local.effective_usage,
                    reserve: non_local.submit_reserve,
                },
            },
            None => ExecutionError::AllocationCapacity {
                required: least.into(),
                available: room,
            },
        });
    }
    Ok(())
}

/// Non-block portion of `settled.unshown` remaining after flooring reported
/// usage at tracked blocks (`device_held`): when `device_usage < device_held`
/// (e.g. silent TTM eviction), `settled.unshown = (device_held - device_usage)
/// + settled.beyond`, so subtracting `device_held - device_usage` leaves
/// `settled.beyond` without double-counting the unshown block bytes.
fn unshown_beyond_bytes(settled: Settled, device_held: u64, device_usage: u64) -> u64 {
    settled
        .unshown
        .saturating_sub(device_held.saturating_sub(device_usage))
}

struct ReconcileSnapshot {
    budgets: Vec<crate::HeapBudget>,
    drm_pool: Option<DrmPoolSample>,
    settled: Settled,
    driver_held: u64,
    driver_usage: u64,
    heap_held: Vec<u64>,
    local_eviction: LocalEviction,
}

/// Detect confirmed `DEVICE_LOCAL` eviction/demotion (Windows WDDM VidMm
/// Local->NonLocal spill or Linux amdgpu TTM VRAM->GTT eviction) while
/// avoiding false positives from post-allocation `VK_EXT_memory_budget`
/// counter lag:
/// - `cross_heap`: `device_held - device_usage` matched by excess usage on
///   non-device-local (shared/GTT) heaps above tracked non-local blocks and
///   normal non-local driver overhead (`non_local_beyond`). Catches both
///   runtime demotion and brand-new blocks placed directly into shared memory.
/// - `lost_residency`: bytes previously confirmed resident on `device_heaps`
///   (`confirmed_resident`, decremented on `Memory::free`) that have since
///   disappeared from `device_usage`.
///
/// Unified GPUs without a separate non-device-local heap (`has_non_local ==
/// false`) always report `LocalEviction::default()`.
fn detect_local_eviction(
    has_non_local: bool,
    device_held: u64,
    device_usage: u64,
    confirmed_resident: u64,
    non_local_held: u64,
    non_local_usage: u64,
    non_local_beyond: u64,
) -> LocalEviction {
    if !has_non_local {
        return LocalEviction::default();
    }
    let local_shortfall = device_held.saturating_sub(device_usage);
    if local_shortfall == 0 {
        return LocalEviction::default();
    }
    let non_local_spill = non_local_usage
        .saturating_sub(non_local_held.saturating_add(non_local_beyond));
    let cross_heap = local_shortfall.min(non_local_spill);
    let lost_residency = confirmed_resident
        .min(device_held)
        .saturating_sub(device_usage);
    let bytes = cross_heap.max(lost_residency);
    let active = lost_residency >= LOCAL_EVICTION_THRESHOLD
        || cross_heap >= CROSS_HEAP_EVICTION_THRESHOLD;
    LocalEviction { bytes, active }
}

/// Apply detected `DEVICE_LOCAL` eviction to computed local heap room: when
/// active eviction is present, local VRAM has 0 free headroom so the ledger
/// shrinks elastic banks and blocks new `DEVICE_LOCAL` allocations until
/// residency recovers; below threshold, deducts conservatively.
fn apply_local_eviction(room: u64, eviction: LocalEviction) -> u64 {
    if eviction.active {
        0
    } else {
        room.saturating_sub(eviction.bytes)
    }
}

/// Live Linux `amdgpu` DRM sysfs pool reading (`mem_info_vram_total`,
/// `mem_info_vram_used`, `mem_info_gtt_total`, `mem_info_gtt_used`) for a
/// unified multi-heap APU.
///
/// Captures both the live TTM pool ceilings (which can vary dynamically) and
/// kernel-wide usage across ALL processes sharing the APU (compositor, browser,
/// desktop apps, and this worker), eliminating two opposite failure modes on
/// Mesa RADV APUs:
/// 1. Issue #893 (Renoir 1/3:2/3 split): `heap[0]` (`dl=false`, `HOST_CACHED`)
///    is physically backed by `gtt_total` (e.g. 48–56 GiB), not RADV's
///    artificial 1/3 `heap[0].size` (17–20 GiB).
/// 2. Issue #865 (Radeon 780M 4 GiB VRAM + 13.34 GiB GTT): system-wide
///    `vram_used + gtt_used` captures competing desktop GPU occupancy before
///    `vkAllocateMemory` / `vkQueueSubmit2` can exhaust TTM and trigger
///    `amdgpu_vm_validate() failed`, while `vram_total - vram_used` bounds
///    live free OS-unmanaged BIOS VRAM (`device_local_left`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DrmPoolSample {
    vram_total: u64,
    vram_used: u64,
    gtt_total: u64,
    gtt_used: u64,
}

impl DrmPoolSample {
    const fn total_bytes(self) -> u64 {
        self.vram_total.saturating_add(self.gtt_total)
    }

    const fn used_bytes(self) -> u64 {
        self.vram_used.saturating_add(self.gtt_used)
    }

    const fn vram_free_bytes(self) -> u64 {
        self.vram_total.saturating_sub(self.vram_used)
    }
}

#[cfg(target_os = "linux")]
fn read_sysfs_u64(path: &std::path::Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

/// Read live `amdgpu` DRM sysfs pool counters from a previously located PCI
/// device directory (`/sys/bus/pci/devices/<dom>:<bus>:<dev>.<fn>`).
#[cfg(target_os = "linux")]
fn read_linux_drm_pool(dir: &std::path::Path) -> Option<DrmPoolSample> {
    let vram_total = read_sysfs_u64(&dir.join("mem_info_vram_total"))?;
    let gtt_total = read_sysfs_u64(&dir.join("mem_info_gtt_total"))?;
    if vram_total.saturating_add(gtt_total) == 0 {
        return None;
    }
    let vram_used = read_sysfs_u64(&dir.join("mem_info_vram_used")).unwrap_or(0);
    let gtt_used = read_sysfs_u64(&dir.join("mem_info_gtt_used")).unwrap_or(0);
    Some(DrmPoolSample {
        vram_total,
        vram_used,
        gtt_total,
        gtt_used,
    })
}

#[cfg(not(target_os = "linux"))]
fn read_linux_drm_pool(_dir: &std::path::Path) -> Option<DrmPoolSample> {
    None
}

/// Locate the Linux `amdgpu` DRM sysfs directory and initial [`DrmPoolSample`]
/// for a unified PCI device across PCI functions `0..8` (#492/#612/#865/#893).
#[cfg(target_os = "linux")]
fn find_linux_drm_sysfs(
    pci: Option<seismic_topology::PciLocation>,
) -> (Option<std::path::PathBuf>, Option<DrmPoolSample>) {
    let Some(seismic_topology::PciLocation { domain, bus, device }) = pci else {
        return (None, None);
    };
    for function in 0..8u8 {
        let dir = std::path::PathBuf::from(format!(
            "/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{device:02x}.{function}"
        ));
        if let Some(sample) = read_linux_drm_pool(&dir) {
            return (Some(dir), Some(sample));
        }
    }
    (None, None)
}

#[cfg(not(target_os = "linux"))]
fn find_linux_drm_sysfs(
    _pci: Option<seismic_topology::PciLocation>,
) -> (Option<std::path::PathBuf>, Option<DrmPoolSample>) {
    (None, None)
}

/// Compute `(driver_usage, driver_held)` over `driver_heaps` for [`settle`].
///
/// On a unified multi-heap APU without DRM sysfs (e.g. RADV inside a container),
/// a non-device-local heap reporting `usage > heap.bytes` is reporting shared /
/// kernel-wide GTT usage rather than private per-heap allocations; substituting
/// `held` for that heap prevents 20+ GiB of shared GTT from poisoning
/// `DriverMemory` (`committed`) and `peak_driver` (#893).
fn driver_settle_inputs(
    driver_heaps: &[u32],
    heaps: &[crate::MemoryHeap],
    budgets: &[crate::HeapBudget],
    heap_held: &[u64],
    unified_multi_heap: bool,
) -> (u64, u64) {
    driver_heaps.iter().fold((0u64, 0u64), |(usage_acc, held_acc), &heap| {
        let idx = heap as usize;
        let held = heap_held[idx];
        let reported = budgets[idx].usage;
        let effective = if unified_multi_heap && !heaps[idx].device_local && reported > heaps[idx].bytes {
            held
        } else {
            reported
        };
        (usage_acc.saturating_add(effective), held_acc.saturating_add(held))
    })
}

/// Single-owner submission/driver reserve on a non-device-local heap:
/// - Discrete GPUs (`unified_multi_heap == false`): `base_submit_reserve`
///   (`vulkan_non_device_local_submit_reserve`), unchanged.
/// - Multi-heap unified APUs (`unified_multi_heap == true`, e.g. Radeon 780M
///   with a 512 MiB BIOS VRAM carve-out paired with a 15.75 GiB GTT heap):
///   at least `unified_multi_heap_device_local_reserve(effective_budget, ...)`
///   (`max(heap_budget / 32, base)` clamped to `[64 MiB, 512 MiB]`, `<= heap_budget / 4`),
///   preventing small-carveout APUs from collapsing their GTT submit reserve
///   to ~22 MiB and starving Linux `amdgpu` TTM / display compositors (#612).
/// - Windows WDDM multi-heap unified APUs (`is_wddm && unified_multi_heap`):
///   also floors at `wddm_non_local_reserve(effective_budget).min(effective_budget / 4)`
///   so Windows Shared GPU Memory preserves the same WDDM VidMm paging and
///   submission margin as discrete WDDM shared apertures (Issue #901).
fn unified_non_device_local_submit_reserve(
    unified_multi_heap: bool,
    is_wddm: bool,
    heap_size: u64,
    reported_budget: u64,
    device_local_bytes: u64,
    least_object: u64,
    base_submit_reserve: u64,
) -> u64 {
    if !unified_multi_heap {
        return base_submit_reserve;
    }
    let effective_budget = if reported_budget > 0 {
        reported_budget.min(heap_size)
    } else {
        heap_size
    };
    let mut reserve = base_submit_reserve.max(seismic_topology::unified_multi_heap_device_local_reserve(
        effective_budget,
        device_local_bytes,
        least_object,
    ));
    if is_wddm {
        let wddm_reserve = seismic_topology::wddm_non_local_reserve(effective_budget)
            .min(effective_budget / 4)
            .min(UNIFIED_MULTI_HEAP_WDDM_SHARED_RESERVE_MAX);
        reserve = reserve.max(wddm_reserve);
    }
    reserve
}

/// Live headroom on a Linux `amdgpu` APU's non-device-local (`HOST_CACHED` /
/// GTT) heap, evaluated directly against kernel `mem_info_gtt_total` and
/// system-wide `mem_info_gtt_used` (floored by our tracked allocations on this
/// heap) rather than Mesa RADV's artificial 1/3 heap split (#893, #865).
fn drm_non_device_local_room(
    drm: DrmPoolSample,
    tracked: u64,
    device_local_bytes: u64,
    least_object: u64,
    base_submit_reserve: u64,
) -> NonDeviceLocalRoom {
    let gtt_reserve = unified_non_device_local_submit_reserve(
        true,
        false,
        drm.gtt_total,
        drm.gtt_total,
        device_local_bytes,
        least_object,
        base_submit_reserve,
    );
    non_device_local_room(
        drm.gtt_total,
        drm.gtt_total,
        drm.gtt_used,
        tracked,
        gtt_reserve,
    )
}

/// Single-owner non-device-local heap room `(room, backed_by_sibling_dl)`:
/// - On Linux `amdgpu` unified multi-heap APUs (`unified_multi_heap && drm.gtt_total > 0`):
///   reads true kernel GTT headroom via [`drm_non_device_local_room`].
/// - On unified multi-heap APUs without DRM sysfs where the driver reports
///   shared/kernel-wide GTT usage exceeding the heap's artificial split size
///   (`reported.usage > heap_size`) while sibling `DEVICE_LOCAL` headroom
///   (`sibling_dl_avail > 0`) remains: evaluates room against `tracked` capped
///   at `sibling_dl_avail` with `backed_by_sibling_dl = true` so small
///   `HOST_CACHED` allocations succeed without double-counting `sibling_dl_avail`
///   in aggregate headroom (#893).
/// - Everywhere else (discrete GPUs, Windows WDDM APUs): standard
///   [`non_device_local_room`].
#[allow(clippy::too_many_arguments)]
fn unified_non_device_local_room(
    unified_multi_heap: bool,
    is_wddm: bool,
    heap_size: u64,
    reported: crate::HeapBudget,
    tracked: u64,
    device_local_bytes: u64,
    least_object: u64,
    base_submit_reserve: u64,
    drm_pool: Option<DrmPoolSample>,
    sibling_dl_avail: u64,
) -> (NonDeviceLocalRoom, bool) {
    if unified_multi_heap {
        if let Some(drm) = drm_pool.filter(|d| d.gtt_total > 0) {
            return (
                drm_non_device_local_room(
                    drm,
                    tracked,
                    device_local_bytes,
                    least_object,
                    base_submit_reserve,
                ),
                false,
            );
        }
    }
    let submit_reserve = unified_non_device_local_submit_reserve(
        unified_multi_heap,
        is_wddm,
        heap_size,
        reported.budget,
        device_local_bytes,
        least_object,
        base_submit_reserve,
    );
    if unified_multi_heap && reported.usage > heap_size && sibling_dl_avail > 0 {
        let mut fallback =
            non_device_local_room(heap_size, reported.budget, tracked, tracked, submit_reserve);
        fallback.available = fallback.available.min(sibling_dl_avail);
        return (fallback, true);
    }
    (
        non_device_local_room(
            heap_size,
            reported.budget,
            reported.usage,
            tracked,
            submit_reserve,
        ),
        false,
    )
}

/// Sum of admissible `DEVICE_LOCAL` room across `device_heaps` on a unified
/// multi-heap device, used as the sibling-headroom bound for the non-sysfs
/// fallback in [`unified_non_device_local_room`].
fn unified_device_local_avail(
    device_heaps: &[u32],
    heaps: &[crate::MemoryHeap],
    budgets: &[crate::HeapBudget],
    heap_held: &[u64],
    device_local_bytes: u64,
    least_object: u64,
) -> u64 {
    device_heaps
        .iter()
        .copied()
        .filter(|&heap| heaps[heap as usize].device_local)
        .fold(0u64, |acc, heap| {
            let idx = heap as usize;
            let dl_reserve = unified_device_local_submit_reserve(
                true,
                heaps[idx].bytes,
                budgets[idx].budget,
                device_local_bytes,
                least_object,
            );
            let avail = device_local_heap_room(
                heaps[idx].bytes,
                budgets[idx].budget,
                budgets[idx].usage,
                heap_held[idx],
                dl_reserve,
            );
            acc.saturating_add(avail)
        })
}

/// Aggregate headroom `(room, effective_usage, reserve)` across `device_heaps`
/// when live Linux `amdgpu` DRM sysfs (`drm_pool`: `vram_total + gtt_total`,
/// system-wide `vram_used + gtt_used`) bounds the shared kernel TTM pool
/// across all processes (#492/#612/#865/#893).
fn drm_pool_room(
    drm_pool: Option<DrmPoolSample>,
    device_heaps: &[u32],
    heap_held: &[u64],
    device_local_bytes: u64,
    least_object: u64,
) -> Option<(u64, u64, u64)> {
    let drm = drm_pool?;
    let cap = drm.total_bytes();
    if cap == 0 {
        return None;
    }
    let tracked_total = device_heaps
        .iter()
        .fold(0u64, |acc, &heap| acc.saturating_add(heap_held[heap as usize]));
    // Authoritative system-wide kernel usage across ALL processes (desktop
    // compositor, browser, this worker), floored by our tracked blocks so
    // lag-free post-allocation accounting holds before pages fault into TTM.
    let effective_usage = drm.used_bytes().max(tracked_total);
    let reserve = seismic_topology::unified_multi_heap_device_local_reserve(
        cap,
        device_local_bytes,
        least_object,
    );
    let limit = cap.saturating_sub(reserve);
    Some((limit.saturating_sub(effective_usage), effective_usage, reserve))
}

/// Aggregate headroom `(room, effective_usage)` across `device_heaps` when
/// topology supplies an authoritative unified heap cap (e.g. Windows WDDM
/// `dedicated + min(shared, host_total / 2)` when `VK_EXT_memory_budget`
/// over-reports above the WDDM residency cliff).
fn unified_heap_cap_room(
    unified_heap_cap: Option<u64>,
    device_heaps: &[u32],
    budgets: &[crate::HeapBudget],
    heap_held: &[u64],
) -> Option<(u64, u64)> {
    let cap = unified_heap_cap?;
    if cap == 0 {
        return None;
    }
    let effective_usage = device_heaps.iter().fold(0u64, |acc, &heap| {
        let idx = heap as usize;
        acc.saturating_add(budgets[idx].usage.max(heap_held[idx]))
    });
    Some((cap.saturating_sub(effective_usage), effective_usage))
}

/// Single-owner submission/driver reserve on a `DEVICE_LOCAL` heap:
/// zero on discrete GPUs (`unified_multi_heap == false`), and bounded via
/// [`seismic_topology::unified_multi_heap_device_local_reserve`] on multi-heap
/// unified APUs (#615).
fn unified_device_local_submit_reserve(
    unified_multi_heap: bool,
    heap_size: u64,
    reported_budget: u64,
    device_local_bytes: u64,
    least_object: u64,
) -> u64 {
    if !unified_multi_heap {
        return 0;
    }
    let effective_budget = if reported_budget > 0 {
        reported_budget.min(heap_size)
    } else {
        heap_size
    };
    seismic_topology::unified_multi_heap_device_local_reserve(
        effective_budget,
        device_local_bytes,
        least_object,
    )
}

/// Admissible `DEVICE_LOCAL` headroom computed from a single coherent
/// `VK_EXT_memory_budget` sample: derives live driver usage (`settle`),
/// `unshown_beyond`, and heap room from the same `budgets` snapshot so neither
/// a transient driver-memory dip nor `usage < held` (silent TTM eviction)
/// inflates admissible room relative to `reconcile`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn coherent_device_local_block_room(
    heap_size: u64,
    heap_budget: u64,
    heap_usage: u64,
    tracked_usage: u64,
    device_usage: u64,
    device_held: u64,
    driver_baseline: u64,
    driver_last_beyond: u64,
    peak_driver: u64,
    dl_reserve: u64,
) -> u64 {
    let settled = settle(device_usage, device_held, driver_baseline, driver_last_beyond);
    let unshown_beyond = unshown_beyond_bytes(settled, device_held, device_usage);
    let additional_driver = peak_driver.saturating_sub(settled.driver);
    device_local_heap_room(heap_size, heap_budget, heap_usage, tracked_usage, dl_reserve)
        .saturating_sub(unshown_beyond)
        .saturating_sub(additional_driver)
}

/// Admissible headroom `(available, excess)` on one heap in `device_heaps`:
/// - `DEVICE_LOCAL` heaps deduct `dl_reserve` (0 on discrete GPUs, bounded
///   unified submission/driver reserve on multi-heap unified APUs) via
///   [`device_local_heap_room_and_excess`].
/// - Non-device-local heaps included in `device_heaps` on unified 2-heap APUs
///   (e.g. Windows AMD Radeon 780M / Strix Halo shared Windows RAM heap, or
///   Linux Vega 11 GTT heap) deduct `submit_reserve` via `non_device_local_room`,
///   matching `candidate_block_room` and `block_kinds` by construction so the
///   ledger never admits bytes that physical pool allocation refuses (#393, #615).
#[cfg(test)]
fn reconcile_heap_room_and_excess(
    heap_bytes: u64,
    device_local: bool,
    reported: crate::HeapBudget,
    tracked: u64,
    submit_reserve: u64,
    dl_reserve: u64,
) -> (u64, u64) {
    if device_local {
        device_local_heap_room_and_excess(
            heap_bytes,
            reported.budget,
            reported.usage,
            tracked,
            dl_reserve,
        )
    } else {
        let room = non_device_local_room(
            heap_bytes,
            reported.budget,
            reported.usage,
            tracked,
            submit_reserve,
        );
        (room.available, room.excess)
    }
}

#[cfg(test)]
fn reconcile_heap_room(
    heap_bytes: u64,
    device_local: bool,
    reported: crate::HeapBudget,
    tracked: u64,
    submit_reserve: u64,
    dl_reserve: u64,
) -> u64 {
    reconcile_heap_room_and_excess(
        heap_bytes,
        device_local,
        reported,
        tracked,
        submit_reserve,
        dl_reserve,
    )
    .0
}

/// Coherent aggregate and per-class headroom across `device_heaps`:
/// - Deducts per-heap overcommit (`excess`) from aggregate `left` so a WDDM
///   budget drop on `heap1` (e.g. `dwm.exe` 6.2 GiB on Strix Halo Windows) is
///   never masked by `saturating_sub(0)` alongside free room on `heap0`.
/// - Reserves bounded submission/driver headroom on `DEVICE_LOCAL` heaps of
///   multi-heap unified APUs (`unified_multi_heap == true`) via the exact same
///   single-owner [`unified_device_local_submit_reserve`] used by
///   `candidate_block_room` and `passable_heap_room` (#615).
/// - Tracks `device_local_left` separately from host-visible heaps so unified
///   Windows APUs never double-count `heap0` as dedicated carve-out supply.
/// - Tracks `max_block_left` (the largest single-heap admissible room) so
///   multi-heap fragmentation (`180 MiB + 180 MiB < 256 MiB`) never tricks
///   bank growth into attempting a block that fits on neither heap.
#[allow(clippy::too_many_arguments)]
fn reconcile_heaps_headroom(
    device_heaps: &[u32],
    heaps: &[crate::MemoryHeap],
    budgets: &[crate::HeapBudget],
    heap_held: &[u64],
    submit_reserve: u64,
    unified_multi_heap: bool,
    is_wddm: bool,
    device_local_bytes: u64,
    least_object: u64,
    drm_pool: Option<DrmPoolSample>,
    unified_heap_cap: Option<u64>,
    unshown_beyond: u64,
    additional_driver: u64,
    local_eviction: LocalEviction,
) -> ReconcileHeadroom {
    let mut total_avail = 0u64;
    let mut total_excess = 0u64;
    let mut dl_avail = 0u64;
    let mut dl_excess = 0u64;
    let mut max_heap_avail = 0u64;
    // Pass 1: `DEVICE_LOCAL` heaps first so `dl_avail` is known before
    // evaluating any sibling non-device-local heap fallback.
    for &heap in device_heaps {
        let idx = heap as usize;
        if !heaps[idx].device_local {
            continue;
        }
        let dl_reserve = unified_device_local_submit_reserve(
            unified_multi_heap,
            heaps[idx].bytes,
            budgets[idx].budget,
            device_local_bytes,
            least_object,
        );
        let (avail, excess) = device_local_heap_room_and_excess(
            heaps[idx].bytes,
            budgets[idx].budget,
            budgets[idx].usage,
            heap_held[idx],
            dl_reserve,
        );
        total_avail = total_avail.saturating_add(avail);
        total_excess = total_excess.saturating_add(excess);
        max_heap_avail = max_heap_avail.max(avail);
        dl_avail = dl_avail.saturating_add(avail);
        dl_excess = dl_excess.saturating_add(excess);
    }
    // Pass 2: non-device-local heaps (`GTT` / Windows shared), using the exact
    // single-owner `unified_non_device_local_room` shared with `candidate_block_room`
    // and `block_kinds`.
    for &heap in device_heaps {
        let idx = heap as usize;
        if heaps[idx].device_local {
            continue;
        }
        let (room, backed_by_sibling_dl) = unified_non_device_local_room(
            unified_multi_heap,
            is_wddm,
            heaps[idx].bytes,
            budgets[idx],
            heap_held[idx],
            device_local_bytes,
            least_object,
            submit_reserve,
            drm_pool,
            dl_avail,
        );
        if !backed_by_sibling_dl {
            total_avail = total_avail.saturating_add(room.available);
            total_excess = total_excess.saturating_add(room.excess);
            max_heap_avail = max_heap_avail.max(room.available);
        }
    }
    if let Some((agg_room, _, _)) = drm_pool_room(
        drm_pool,
        device_heaps,
        heap_held,
        device_local_bytes,
        least_object,
    ) {
        total_avail = total_avail.min(agg_room);
        max_heap_avail = max_heap_avail.min(agg_room);
        dl_avail = dl_avail.min(agg_room);
        if let Some(drm) = drm_pool {
            // On Linux `amdgpu` APUs, RADV's `DEVICE_LOCAL` heap spans both
            // BIOS VRAM and GTT, while `device_local_left` specifically bounds
            // OS-unmanaged BIOS carve-out supply (`with_dedicated_free`). Cap
            // it by true live free BIOS VRAM (`vram_total - vram_used`) so
            // full BIOS VRAM never fabricates phantom free RAM from GTT (#865).
            dl_avail = dl_avail.min(drm.vram_free_bytes());
        }
    }
    if let Some((cap_room, _)) = unified_heap_cap_room(
        unified_heap_cap,
        device_heaps,
        budgets,
        heap_held,
    ) {
        total_avail = total_avail.min(cap_room);
        max_heap_avail = max_heap_avail.min(cap_room);
        dl_avail = dl_avail.min(cap_room);
    }
    let common_deduct = unshown_beyond.saturating_add(additional_driver);
    let left = apply_local_eviction(
        total_avail
            .saturating_sub(total_excess)
            .saturating_sub(common_deduct),
        local_eviction,
    );
    let device_local_left = apply_local_eviction(
        dl_avail
            .saturating_sub(dl_excess)
            .saturating_sub(common_deduct),
        local_eviction,
    );
    let max_block_left = apply_local_eviction(
        max_heap_avail.saturating_sub(common_deduct),
        local_eviction,
    )
    .min(left);
    ReconcileHeadroom {
        left,
        device_local_left,
        max_block_left,
    }
}

/// Available bytes and overcommit excess `(available, excess)` on a
/// `DEVICE_LOCAL` heap: respects the live `heap_budget` (recovering
/// immediately when a competing process exits), floors usage at our tracked
/// blocks so silent GTT eviction never reads back as free VRAM, and keeps
/// `reserve` bytes free (0 on discrete GPUs, bounded submission/driver reserve
/// on multi-heap unified APUs, #615).
fn device_local_heap_room_and_excess(
    heap_size: u64,
    heap_budget: u64,
    heap_usage: u64,
    tracked_usage: u64,
    reserve: u64,
) -> (u64, u64) {
    let effective_budget = if heap_budget > 0 {
        heap_budget.min(heap_size)
    } else {
        heap_size
    };
    let effective_usage = heap_usage.max(tracked_usage);
    let limit = effective_budget.saturating_sub(reserve);
    (
        limit.saturating_sub(effective_usage),
        effective_usage.saturating_sub(limit),
    )
}

/// Available bytes on a `DEVICE_LOCAL` heap ([`device_local_heap_room_and_excess`]).
fn device_local_heap_room(
    heap_size: u64,
    heap_budget: u64,
    heap_usage: u64,
    tracked_usage: u64,
    reserve: u64,
) -> u64 {
    device_local_heap_room_and_excess(heap_size, heap_budget, heap_usage, tracked_usage, reserve).0
}

/// Available bytes for a new dedicated pool block on a non-device-local
/// (GTT / Windows shared) heap, keeping `submit_reserve` free and guarding
/// against lagging `VK_EXT_memory_budget` usage counters via `tracked_usage`.
fn non_device_local_room(
    heap_size: u64,
    heap_budget: u64,
    heap_usage: u64,
    tracked_usage: u64,
    submit_reserve: u64,
) -> NonDeviceLocalRoom {
    let effective_budget = if heap_budget > 0 {
        heap_budget.min(heap_size)
    } else {
        heap_size
    };
    let effective_usage = heap_usage.max(tracked_usage);
    let limit = effective_budget.saturating_sub(submit_reserve);
    let available = limit.saturating_sub(effective_usage);
    let excess = effective_usage.saturating_sub(limit);
    NonDeviceLocalRoom {
        effective_budget,
        effective_usage,
        submit_reserve,
        available,
        excess,
    }
}

/// Available bytes on a passable device-local heap (e.g. a UMA BIOS carve-out
/// or multi-heap APU `DEVICE_LOCAL` heap with a shared heap behind it),
/// guarding against lagging `VK_EXT_memory_budget` `heapUsage` via
/// `tracked_usage` and keeping `reserve` bytes free for submission/driver
/// overhead (#615).
fn passable_device_local_block_room(
    heap_size: u64,
    heap_budget: u64,
    heap_usage: u64,
    tracked_usage: u64,
    reserve: u64,
) -> u64 {
    heap_budget
        .min(heap_size)
        .saturating_sub(reserve)
        .saturating_sub(heap_usage.max(tracked_usage))
}

/// Excess bytes to trim from a non-dedicated pool block charge when its heap's
/// current headroom (`room`) cannot hold the grown slab. Dedicated blocks
/// already match their allocation, and no block shrinks below `least`.
fn trim_for_room(charged_bytes: u64, least: u64, room: u64, dedicated: bool) -> u64 {
    if !dedicated && charged_bytes > room {
        charged_bytes.saturating_sub(least)
    } else {
        0
    }
}

/// Buffer usage flags for a block. Staging blocks omit
/// `SHADER_DEVICE_ADDRESS` because they are only used by `vkCmdCopyBuffer`.
fn block_buffer_usage(shader_addressable: bool) -> vk::BufferUsageFlags {
    // Any buffer may hold a grid a launch wrote (`DirectLaunch::grid`).
    let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::INDIRECT_BUFFER;
    if shader_addressable {
        usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    }
    usage
}

fn block_buffer_create_info<'a>(
    bytes: u64,
    shader_addressable: bool,
    families: &'a [u32],
) -> vk::BufferCreateInfo<'a> {
    vk::BufferCreateInfo::default()
        .size(bytes)
        .usage(block_buffer_usage(shader_addressable))
        .sharing_mode(if families.len() > 1 {
            vk::SharingMode::CONCURRENT
        } else {
            vk::SharingMode::EXCLUSIVE
        })
        .queue_family_indices(if families.len() > 1 { families } else { &[] })
}

/// Query `VkMemoryRequirements::memoryTypeBits` for a block buffer using
/// Vulkan 1.3 `maintenance4` (`vkGetDeviceBufferMemoryRequirements`), without
/// creating a `VkBuffer`.
fn buffer_memory_type_bits(device: &ash::Device, families: &[u32], shader_addressable: bool) -> u32 {
    let info = block_buffer_create_info(4, shader_addressable, families);
    let query = vk::DeviceBufferMemoryRequirements::default().create_info(&info);
    let mut requirements = vk::MemoryRequirements2::default();
    unsafe { device.get_device_buffer_memory_requirements(&query, &mut requirements) };
    requirements.memory_requirements.memory_type_bits
}

/// A block of `charge`'s bytes on `pool`'s type, mapped persistently where
/// the type is mappable. The memory the buffer requires beyond them (its
/// allocation's rounding) is charged to the same entry before the memory is
/// allocated, so the charge is the memory's exact bytes.
fn create_block(
    memory_owner: &Memory,
    device: &ash::Device,
    pool: PoolType,
    dedicated: bool,
    shader_addressable: bool,
    owner: Option<Weak<dyn Entry>>,
    mut holding: Holding<'_>,
) -> Result<(Arc<Block>, Option<Carved>), ExecutionError> {
    // Every memory object holds at least the hardware/API minimum
    // (`Memory::hard_least_object`) so `maxMemoryAllocationCount` is respected
    // by construction. Growing further to the soft packing target
    // (`Memory::least_object`) is best-effort: when the store's uncommitted
    // room is tight, never refuse an already-admitted allocation solely for
    // soft slack (matching `device_block_packing(Vulkan)`'s 1-byte granularity).
    if let Some(hard_short) = memory_owner
        .hard_least_object
        .checked_sub(holding.bytes())
        .filter(|&short| short > 0)
    {
        holding.grow_hard(hard_short)?;
    }
    if let Some(soft_short) = memory_owner
        .least_object
        .checked_sub(holding.bytes())
        .filter(|&short| short > 0)
    {
        let _ = holding.grow_soft(soft_short);
    }
    let bytes = holding.bytes();
    let info = block_buffer_create_info(bytes, shader_addressable, memory_owner.families.as_slice());
    let buffer = crate::device::memory_call_on_heap(
        unsafe { device.create_buffer(&info, None) },
        "vkCreateBuffer",
        bytes,
        pool.heap,
        memory_owner,
        ExecutionError::AllocationFailed,
    )?;
    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let refuse = |error: ExecutionError| -> Result<(Arc<Block>, Option<Carved>), ExecutionError> {
        unsafe { device.destroy_buffer(buffer, None) };
        Err(error)
    };
    if requirements.memory_type_bits & (1 << pool.memory_type) == 0 {
        return refuse(ExecutionError::AllocationFailed(format!(
            "memory type {} cannot back a storage buffer",
            pool.memory_type
        )));
    }
    let allocated_bytes = requirements.size.max(bytes);
    if let Err(refused) = holding.grow_padding(allocated_bytes - bytes) {
        return refuse(refused);
    }
    // The charge taken, the block's memory joins the heap within one
    // transition, until it is counted.
    let _transition = memory_owner.transition();
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut priority_info = vk::MemoryPriorityAllocateInfoEXT::default();
    let mut allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(allocated_bytes)
        .memory_type_index(pool.memory_type);
    if shader_addressable {
        allocate = allocate.push_next(&mut flags);
    }
    if memory_owner.memory_priority {
        let priority = owner
            .as_ref()
            .and_then(Weak::upgrade)
            .map_or(0.5, |entry| entry.residency_priority())
            .clamp(0.0, 1.0);
        priority_info = priority_info.priority(priority);
        allocate = allocate.push_next(&mut priority_info);
    }
    let memory = match crate::device::memory_call_on_heap(
        unsafe { device.allocate_memory(&allocate, None) },
        "vkAllocateMemory",
        bytes,
        pool.heap,
        memory_owner,
        ExecutionError::AllocationFailed,
    ) {
        Ok(memory) => memory,
        Err(error) => {
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(error);
        }
    };
    let bound = crate::device::memory_call_on_heap(
        unsafe { device.bind_buffer_memory(buffer, memory, 0) },
        "vkBindBufferMemory",
        bytes,
        pool.heap,
        memory_owner,
        ExecutionError::AllocationFailed,
    );
    let mapped = bound.and_then(|()| match pool.mapped {
        true => crate::device::memory_call_on_heap(
            unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) },
            "vkMapMemory",
            bytes,
            pool.heap,
            memory_owner,
            ExecutionError::AllocationFailed,
        )
        .map(|pointer| pointer.cast::<u8>()),
        false => Ok(std::ptr::null_mut()),
    });
    let mapped = match mapped {
        Ok(mapped) => mapped,
        Err(error) => {
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return Err(error);
        }
    };
    let address = shader_addressable.then(|| unsafe {
        device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    });
    let (held, carved) = holding.held();
    let block = Arc::new(Block {
        kind: pool.kind,
        memory_type: pool.memory_type,
        heap: pool.heap,
        memory,
        buffer,
        address,
        bytes,
        allocated_bytes,
        mapped,
        owner,
        dedicated,
        free: Mutex::new(FreeRanges::new(bytes)),
        held,
    });
    memory_owner.count(&block);
    Ok((block, carved))
}

/// A range of a block. [`Buffer`] releases it on drop; the device's own
/// ranges (argument chunks, staging) live until the device is destroyed.
pub(crate) struct Range {
    /// The pool it returns to; none for a block of its own
    /// ([`Memory::block`]).
    pool: Option<Arc<Pool>>,
    block: Arc<Block>,
    offset: u64,
    bytes: u64,
}

impl Range {
    pub(crate) fn address(&self) -> u64 {
        self.block
            .address
            .expect("device address requested for a block without shader device address")
            + self.offset
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn raw(&self) -> vk::Buffer {
        self.block.buffer
    }

    /// Offset of the range in its block's `VkBuffer`.
    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    /// The range's bytes through the persistent mapping, when mapped.
    pub(crate) fn mapped(&self) -> Option<*mut u8> {
        (!self.block.mapped.is_null())
            .then(|| unsafe { self.block.mapped.add(self.offset as usize) })
    }

    /// Verify that `[offset, offset + bytes)` lies within this range without
    /// overflowing `u64`.
    pub(crate) fn check_span(&self, offset: u64, bytes: u64) {
        assert!(
            offset.checked_add(bytes).is_some_and(|end| end <= self.bytes),
            "range access [{offset}..+{bytes}) exceeds range length {}",
            self.bytes,
        );
    }

    /// Host write of mapped storage: a plain memory write followed by a full
    /// fence to drain per-core x86 write-combining buffers (`Contract::Upload`)
    /// before another thread submits device work reading this range.
    pub(crate) fn write_mapped(&self, offset: u64, bytes: &[u8]) {
        let base = self
            .mapped()
            .expect("write_mapped precondition: the storage is mapped");
        self.check_span(offset, bytes.len() as u64);
        // SAFETY: the bytes lie inside this range of the mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(offset as usize), bytes.len())
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    pub(crate) fn read_mapped(&self, offset: u64, into: &mut [u8]) {
        let base = self
            .mapped()
            .expect("read_mapped precondition: the storage is mapped");
        self.check_span(offset, into.len() as u64);
        // SAFETY: the bytes lie inside this range of the mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(base.add(offset as usize), into.as_mut_ptr(), into.len())
        };
    }
}

/// One allocation of the opened device. Its storage returns to its block
/// when it drops, and its bytes leave its entry; the runtime drops it only
/// after the device work using it.
pub struct Buffer {
    device: Arc<Inner>,
    /// A pool range's bytes, carved from its block for the allocation's
    /// entry; none for a block of its own, whose charge is the entry's
    /// already. Returned to the block's entry first as the buffer drops,
    /// before the release that frees a block it empties with its charge.
    carved: Option<Carved>,
    range: Range,
}

impl Buffer {
    pub(crate) fn new(device: Arc<Inner>, range: Range, carved: Option<Carved>) -> Self {
        Self { device, carved, range }
    }

    /// Device address of the allocation's first byte.
    pub fn address(&self) -> u64 {
        self.range.address()
    }

    pub fn bytes(&self) -> u64 {
        self.range.bytes()
    }

    /// The kind the allocation lies in: the topology kind it was asked for
    /// (preserving store/path accounting even when resolved to a sibling
    /// Vulkan memory type on the same heap).
    pub fn kind(&self) -> u32 {
        self.range.block.kind
    }

    /// The host address of the allocation's first byte through its
    /// persistent mapping, when its memory is host-visible.
    pub fn host_address(&self) -> Option<std::ptr::NonNull<u8>> {
        self.range.mapped().and_then(std::ptr::NonNull::new)
    }

    pub(crate) fn range(&self) -> &Range {
        &self.range
    }
}

impl Drop for Buffer {
    /// The carved bytes return to the block's charge, then the range to its
    /// pool: a drop body runs before the fields drop, so a block the release
    /// frees would otherwise free its whole charge while the range's bytes
    /// still lay outside it, and the carve's return would free them twice.
    fn drop(&mut self) {
        drop(self.carved.take());
        self.device.memory.release(&self.device.device, &self.range);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A usage showing every block stands: beyond the blocks, the outside
    /// usage up to the baseline and the driver's past it.
    #[test]
    fn a_usage_showing_every_block_settles_the_driver_past_the_baseline() {
        assert_eq!(settle(1000, 600, 100, 0), Settled { beyond: 400, driver: 300, unshown: 0 });
        assert_eq!(settle(600, 600, 100, 400), Settled { beyond: 0, driver: 0, unshown: 0 });
    }

    /// A driver that shows an allocation of ours late leaves the usage
    /// below the blocks: the reading is deferred, standing for the last
    /// one that showed every block, with the bytes not shown yet, which the
    /// grant is read against. It never panics and never moves the driver's
    /// charge.
    #[test]
    fn a_usage_below_the_blocks_defers_the_reading() {
        let shown = settle(1000, 600, 100, 0);
        // A 500-byte block allocated, the usage not showing it yet.
        let lagging = settle(1000, 1100, 100, shown.beyond);
        assert_eq!(lagging, Settled { beyond: 400, driver: 300, unshown: 500 });
        // Shown at last: the same driver figure, nothing deferred.
        assert_eq!(settle(1500, 1100, 100, lagging.beyond), Settled { beyond: 400, driver: 300, unshown: 0 });
    }

    /// The outside usage is read again at each reading: falling below the
    /// baseline and rising back to it, it never reads as the driver's.
    #[test]
    fn outside_usage_falling_and_rising_back_is_never_the_drivers() {
        let baseline = 300;
        assert_eq!(settle(600 + 300, 600, baseline, 300).driver, 0);
        assert_eq!(settle(600 + 50, 600, baseline, 300).driver, 0, "the outside usage fell");
        assert_eq!(settle(600 + 300, 600, baseline, 50).driver, 0, "and rose back: still not the driver's");
        assert_eq!(settle(600 + 380, 600, baseline, 300).driver, 80, "past the baseline, the driver's");
    }

    #[test]
    fn owned_heap_observation_counts_padding_without_exposing_it() {
        let mut block = block(4096);
        Arc::get_mut(&mut block).unwrap().allocated_bytes = 8192;
        assert_eq!(block.heap_bytes(&[0]), 8192);
        assert_eq!(block.heap_bytes(&[1]), 0);
        assert_eq!(block.take(4096, 1), Some(0));
        assert_eq!(block.take(1, 1), None, "allocation padding is not usable buffer space");
    }

    fn block(bytes: u64) -> Arc<Block> {
        Arc::new(Block {
            kind: 0,
            memory_type: 0,
            heap: 0,
            memory: vk::DeviceMemory::null(),
            buffer: vk::Buffer::null(),
            address: Some(0),
            bytes,
            allocated_bytes: bytes,
            mapped: std::ptr::null_mut(),
            owner: None,
            dedicated: false,
            free: Mutex::new(FreeRanges::new(bytes)),
            held: Held::Charged({
                let entry = tally();
                Charge::took(&entry.change(), &entry, bytes, Wiring::Pageable).into_carvable()
            }),
        })
    }

    fn tally() -> Arc<dyn Entry> {
        Arc::new(seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam))
    }

    fn range(block: &Arc<Block>, bytes: u64) -> Range {
        Range {
            pool: None,
            block: block.clone(),
            offset: block
                .take(bytes, MINIMUM_ALIGNMENT)
                .expect("the block has room"),
            bytes,
        }
    }

    /// What `VK_EXT_memory_budget` reports as the pool's usage: every block
    /// it holds, whether or not any allocation remains in it.
    fn usage(pool: &Pool) -> u64 {
        pool.blocks
            .lock()
            .unwrap()
            .iter()
            .map(|block| block.bytes)
            .sum()
    }

    /// Retained state fills blocks; releasing it (the engine's release order
    /// evicting retained prefixes and shrinking their slabs) must return
    /// every block it emptied to the device, or the budget less usage the
    /// engine admits a claim against never grows and a claim larger than the
    /// headroom is refused although the released bytes are free.
    #[test]
    fn released_storage_returns_emptied_blocks_to_the_device() {
        const SLAB: u64 = 64 << 20;
        let pool = Pool {
            kinds: vec![0],
            charged: Charged::Kind,
            passable: Vec::new(),
            last: PoolType {
                kind: 0,
                memory_type: 0,
                heap: 0,
                mapped: false,
            },
            blocks: Mutex::new(Vec::new()),
        };
        let blocks = (0..4).map(|_| block(16 * SLAB)).collect::<Vec<_>>();
        pool.blocks.lock().unwrap().extend(blocks.iter().cloned());
        // The model's resident storage occupies the first block; retained
        // state fills the rest, one slab beside it in the first block.
        let model = range(&blocks[0], 15 * SLAB);
        let retained = blocks
            .iter()
            .enumerate()
            .flat_map(|(index, block)| {
                let slabs = if index == 0 { 1 } else { 16 };
                (0..slabs)
                    .map(|_| range(block, SLAB))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(usage(&pool), 64 * SLAB);

        let mut freed = Vec::new();
        for slab in &retained {
            freed.extend(pool.give(slab));
        }
        // Each emptied block left the pool once, for the caller to free; the
        // block still holding the model stays.
        assert_eq!(freed.len(), 3);
        assert!(freed
            .iter()
            .all(|block| blocks[1..].iter().any(|other| Arc::ptr_eq(block, other))));
        assert_eq!(usage(&pool), 16 * SLAB);
        assert!(Arc::ptr_eq(&pool.blocks.lock().unwrap()[0], &blocks[0]));

        // The block keeps its free space for later allocations until its
        // last allocation is released too.
        let reused = range(&blocks[0], SLAB);
        assert!(pool.give(&reused).is_none());
        assert!(pool.give(&model).is_some());
        assert_eq!(usage(&pool), 0);
    }

    #[test]
    fn range_check_span_accepts_in_bounds_spans() {
        let blk = block(256);
        let sub = range(&blk, 64);
        sub.check_span(0, 0);
        sub.check_span(0, 64);
        sub.check_span(64, 0);
        sub.check_span(32, 32);
    }

    #[test]
    #[should_panic(expected = "exceeds range length")]
    fn range_check_span_rejects_past_end() {
        let blk = block(256);
        let sub = range(&blk, 64);
        sub.check_span(32, 33);
    }

    #[test]
    #[should_panic(expected = "exceeds range length")]
    fn range_check_span_rejects_offset_past_end() {
        let blk = block(256);
        let sub = range(&blk, 64);
        sub.check_span(65, 0);
    }

    #[test]
    fn device_local_heap_room_tracks_live_budget_recovery_and_tracked_usage_floor() {
        const GIB: u64 = 1 << 30;
        let heap_size = 13 * GIB;
        // When a competing process exits and live `heap_budget` rises back to
        // `heap_size`, room recovers immediately without a permanent opening
        // budget freeze.
        assert_eq!(
            device_local_heap_room(heap_size, heap_size, 11 * GIB, 11 * GIB, 0),
            2 * GIB,
        );
        // When silent TTM eviction drops reported `heap_usage` below our
        // tracked `DEVICE_LOCAL` blocks, `tracked_usage` floors usage so
        // evicted blocks never read back as free VRAM.
        assert_eq!(
            device_local_heap_room(heap_size, heap_size, 5 * GIB, 12 * GIB, 0),
            GIB,
        );
        // A falling live `heap_budget` tightens room immediately.
        assert_eq!(
            device_local_heap_room(heap_size, 12 * GIB, 11 * GIB, 11 * GIB, 0),
            GIB,
        );
    }

    #[test]
    fn single_type_pool_last_candidate_enforces_admissible_room_over_raw_headroom() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let heap_size = 13 * GIB;
        let tracked = 12 * GIB + 800 * MIB;
        let evicted_usage = 5 * GIB;
        let least = 256 * MIB;
        // Raw `heap_budget - evicted_usage` looks like 8 GiB (>= 256 MiB least),
        // because silent TTM eviction dropped reported `heap_usage`.
        let raw_room = heap_size.saturating_sub(evicted_usage);
        assert!(raw_room >= least);
        // Admissible room floors usage at `tracked`, leaving only 224 MiB (< least).
        let admissible_room =
            device_local_heap_room(heap_size, heap_size, evicted_usage, tracked, 0);
        assert_eq!(admissible_room, 224 * MIB);
        assert!(admissible_room < least);
        // A one-type storage pool (`passable` empty, hits `pool.last` directly)
        // must refuse rather than bypass the tracked-usage floor.
        let err = admit_last_pool_candidate(least, admissible_room, None, false)
            .expect_err("non-staging single-type pool must refuse when admissible room < least");
        assert!(matches!(
            err,
            ExecutionError::AllocationCapacity { available, .. } if available == admissible_room
        ));
        // Mandatory submission staging is permitted to draw from the reserve.
        assert!(admit_last_pool_candidate(least, admissible_room, None, true).is_ok());

        // Non-device-local (shared/GTT) heap refusal must emit `HeapReserve`
        // carrying the exact heap index and room so discrete-GPU callers route
        // relief to `HostStaging` rather than `DeviceMemory`.
        let non_local = non_device_local_room(16 * GIB, 16 * GIB, 0, 16 * GIB - 512 * MIB, 512 * MIB);
        assert_eq!(non_local.available, 0);
        assert_eq!(non_local.excess, 0);
        let shared_err = admit_last_pool_candidate(least, non_local.available, Some((1, non_local)), false)
            .expect_err("exhausted non-device-local heap must refuse");
        assert_eq!(shared_err.capacity_refusal(), Some((least, 0)));
        assert!(matches!(
            shared_err,
            ExecutionError::DeviceRefused {
                required,
                reading: RefusalReading::HeapReserve { heap: 1, budget, usage, reserve },
            } if required == least
                && budget == non_local.effective_budget
                && usage == non_local.effective_usage
                && reserve == non_local.submit_reserve
        ));
        // When external budget tightens below tracked usage + reserve, `excess`
        // reports the exact overage so elastic host banks can shrink.
        let tightened = non_device_local_room(16 * GIB, 12 * GIB, 13 * GIB, 13 * GIB, 512 * MIB);
        assert_eq!(tightened.available, 0);
        assert_eq!(tightened.excess, GIB + 512 * MIB);
    }

    #[test]
    fn peak_to_dip_coherent_sample_holds_driver_reserve_on_final_candidate() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let heap_size = 13 * GIB;
        let held = 12 * GIB + 750 * MIB;
        let baseline = 0;
        let peak_driver = 100 * MIB;
        // Cached `driver.beyond` is still at the 100 MiB peak from the last
        // reconciliation, while the live `budgets` sample dipped to 20 MiB
        // driver usage (`usage = held + 20 MiB`), making raw free rise by
        // +80 MiB.
        let cached_beyond = peak_driver;
        let dipped_usage = held + 20 * MIB;
        let least = 200 * MIB;
        // Without coherent live-driver settlement, `device_local_heap_room`
        // alone sees +80 MiB of transient dip (254 MiB >= 200 MiB least).
        let unreserved_dip_room =
            device_local_heap_room(heap_size, heap_size, dipped_usage, held, 0);
        assert!(unreserved_dip_room >= least);
        // Deriving `live_driver` (20 MiB) from the same `budgets` sample
        // deducts `peak_driver - live_driver` (80 MiB), holding admissible
        // room at the true 174 MiB (< 200 MiB least) so `pool.last` refuses.
        let coherent_room = coherent_device_local_block_room(
            heap_size,
            heap_size,
            dipped_usage,
            held,
            dipped_usage,
            held,
            baseline,
            cached_beyond,
            peak_driver,
            0,
        );
        assert_eq!(coherent_room, unreserved_dip_room - 80 * MIB);
        assert!(coherent_room < least);
        let err = admit_last_pool_candidate(least, coherent_room, None, false)
            .expect_err("peak-to-dip transient free bytes must not admit final storage candidate");
        assert!(matches!(
            err,
            ExecutionError::AllocationCapacity { available, .. } if available == coherent_room
        ));
    }

    #[test]
    fn usage_below_held_deducts_unshown_beyond_on_final_candidate() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let heap_size = 13 * GIB;
        let held = 12 * GIB + 750 * MIB;
        let baseline = 0;
        let prior_beyond = 100 * MIB;
        let peak_driver = 100 * MIB;
        // `usage = held - 1 MiB`: `settle` carries `last_beyond = 100 MiB`
        // (`settled.driver == peak_driver`, so `additional_driver == 0`), and
        // `device_local_heap_room` alone floors usage to `held` (274 MiB),
        // omitting `unshown_beyond = 100 MiB`.
        let usage = held - MIB;
        let least = 200 * MIB;
        let floor_only_room =
            device_local_heap_room(heap_size, heap_size, usage, held, 0);
        assert!(floor_only_room >= least);
        // Sharing `unshown_beyond_bytes` with `reconcile` deducts the carried
        // 100 MiB `beyond`, leaving 174 MiB (< 200 MiB least) so `pool.last`
        // refuses consistently with `reconcile`.
        let coherent_room = coherent_device_local_block_room(
            heap_size,
            heap_size,
            usage,
            held,
            usage,
            held,
            baseline,
            prior_beyond,
            peak_driver,
            0,
        );
        assert_eq!(coherent_room, floor_only_room - prior_beyond);
        assert!(coherent_room < least);
        let err = admit_last_pool_candidate(least, coherent_room, None, false)
            .expect_err("usage < held must deduct carried unshown_beyond before admitting pool.last");
        assert!(matches!(
            err,
            ExecutionError::AllocationCapacity { available, .. } if available == coherent_room
        ));
    }

    #[test]
    fn coherent_snapshot_prevents_double_subtract_when_blocks_free_after_epoch() {
        // Epoch snapshot had `usage = 6`, `held = 10`, `beyond = 0`:
        // `settled.unshown = 4` (entirely unshown blocks, `settled.beyond = 0`).
        // With coherent `device_held = 10` from the same epoch, `unshown_beyond`
        // is `0` (already floored by `heap_held = 10`), whereas re-reading a
        // post-release `device_held = 6` would falsely treat all 4 as unshown
        // beyond and double-subtract them.
        let settled = settle(6, 10, 0, 0);
        assert_eq!(settled.unshown, 4);
        assert_eq!(unshown_beyond_bytes(settled, 10, 6), 0);
        assert_eq!(
            coherent_device_local_block_room(16, 16, 6, 10, 6, 10, 0, 0, 0, 0),
            6,
        );
    }

    #[test]
    #[should_panic(expected = "exceeds range length")]
    fn range_check_span_rejects_u64_overflow() {
        let blk = block(256);
        let sub = range(&blk, 64);
        sub.check_span(u64::MAX - 8, 16);
    }

    #[test]
    fn staging_omits_shader_device_address_while_kind_and_arguments_keep_it() {
        assert!(!Charged::Staging.shader_addressable());
        assert!(Charged::Staging.mandatory_submission());
        assert!(Charged::Arguments.shader_addressable());
        assert!(Charged::Arguments.mandatory_submission());
        assert!(Charged::Kind.shader_addressable());
        assert!(!Charged::Kind.mandatory_submission());

        let staging_usage = block_buffer_usage(Charged::Staging.shader_addressable());
        assert!(!staging_usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS));
        assert!(staging_usage.contains(vk::BufferUsageFlags::TRANSFER_SRC));
        assert!(staging_usage.contains(vk::BufferUsageFlags::TRANSFER_DST));

        let arguments_usage = block_buffer_usage(Charged::Arguments.shader_addressable());
        assert!(arguments_usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS));

        let kind_usage = block_buffer_usage(Charged::Kind.shader_addressable());
        assert!(kind_usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS));
    }

    #[test]
    fn mandatory_arguments_draw_from_submit_reserve_while_kind_upload_respects_it() {
        const KIB: u64 = 1 << 10;
        const MIB: u64 = 1 << 20;
        const CHUNK: u64 = 256 * KIB;
        let non_local = NonDeviceLocalRoom {
            effective_budget: 14 * 1024 * MIB,
            effective_usage: 14 * 1024 * MIB - 487 * MIB,
            submit_reserve: 487 * MIB,
            available: 0,
            excess: 0,
        };
        // `Charged::Kind` (user upload) is blocked by `submit_reserve` (`available == 0`).
        let kind_err = admit_last_pool_candidate(
            CHUNK,
            non_local.available,
            Some((0, non_local)),
            Charged::Kind.mandatory_submission(),
        )
        .expect_err("Charged::Kind must respect submit_reserve");
        assert!(matches!(
            kind_err,
            ExecutionError::DeviceRefused {
                required: CHUNK,
                reading: RefusalReading::HeapReserve { heap: 0, .. },
            }
        ));
        // `Charged::Arguments` (mandatory submission) draws from `submit_reserve`.
        admit_last_pool_candidate(
            CHUNK,
            487 * MIB,
            None,
            Charged::Arguments.mandatory_submission(),
        )
        .expect("Charged::Arguments must be admitted inside submit_reserve");

        // When ledger `allocatable == 0` (because `submit_reserve` was excluded
        // from the ledger's grant) and physical heap still has 487 MiB inside
        // `submit_reserve`, `charge_pool_block_unowned` succeeds for mandatory
        // submission pools via `Charge::took`, refuses when even `submit_reserve`
        // is exhausted (`room < least`), and refuses for `Charged::Kind`.
        let identity = seismic_topology::StoreIdentity::HostRam;
        let own_tally = seismic_memory::entry::Tally::limited(identity, 0);
        let own: Arc<dyn Entry> = Arc::new(own_tally.clone());
        let change = own.change();

        assert!(
            charge_pool_block_unowned(
                &change,
                &own,
                None,
                BLOCK_CAP_BYTES,
                CHUNK,
                CHUNK,
                487 * MIB,
                false,
                Charged::Kind.mandatory_submission(),
            )
            .is_err(),
            "Charged::Kind must still refuse when ledger allocatable == 0"
        );
        assert!(
            charge_pool_block_unowned(
                &change,
                &own,
                None,
                BLOCK_CAP_BYTES,
                CHUNK,
                CHUNK,
                CHUNK - 1,
                false,
                Charged::Arguments.mandatory_submission(),
            )
            .is_err(),
            "Charged::Arguments must refuse when even physical submit_reserve < least"
        );

        let mut holding = charge_pool_block_unowned(
            &change,
            &own,
            None,
            BLOCK_CAP_BYTES,
            CHUNK,
            CHUNK,
            487 * MIB,
            false,
            Charged::Arguments.mandatory_submission(),
        )
        .expect("Charged::Arguments must succeed inside physical submit_reserve even when ledger allocatable == 0");
        assert_eq!(holding.bytes(), CHUNK);
        assert_eq!(own_tally.held(), CHUNK);
        // Best-effort soft packing (`least_object`) must NOT over-allocate via `took_more`.
        assert!(holding.grow_soft(64 * MIB).is_err());
        assert_eq!(holding.bytes(), CHUNK);
        // Mandatory hardware minimum (`hard_least_object`) and alignment padding succeed via `took_more`.
        holding.grow_hard(CHUNK).unwrap();
        holding.grow_padding(64 * KIB).unwrap();
        assert_eq!(holding.bytes(), 2 * CHUNK + 64 * KIB);
        assert_eq!(own_tally.held(), 2 * CHUNK + 64 * KIB);
        let (Held::Charged(carvable), carved) = holding.held() else {
            panic!("Holding::Mandatory must yield Held::Charged");
        };
        assert!(carved.is_none());
        carvable.release(&change);
        assert_eq!(own_tally.held(), 0);
    }

    #[test]
    #[should_panic(expected = "without shader device address")]
    fn range_address_panics_on_non_addressable_block() {
        let mut blk = block(256);
        Arc::get_mut(&mut blk).unwrap().address = None;
        let sub = range(&blk, 64);
        let _ = sub.address();
    }

    #[test]
    fn trim_for_room_caps_non_dedicated_slab_growth_when_headroom_is_tight() {
        const MIB: u64 = 1 << 20;
        // Ample headroom: keep the grown 512 MiB slab.
        assert_eq!(trim_for_room(512 * MIB, 4 * MIB, 1024 * MIB, false), 0);
        // Tight headroom: shrink a 512 MiB slab back to `least` (4 MiB).
        assert_eq!(trim_for_room(512 * MIB, 4 * MIB, 128 * MIB, false), 508 * MIB);
        // Zero headroom: still never shrinks below `least`.
        assert_eq!(trim_for_room(512 * MIB, 4 * MIB, 0, false), 508 * MIB);
        // Dedicated block: never trimmed.
        assert_eq!(trim_for_room(512 * MIB, 512 * MIB, 128 * MIB, true), 0);
    }

    #[test]
    fn non_device_local_block_room_reserves_submit_headroom_and_respects_tracked_usage() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        // Derived reserve: 32 MiB double-buffered staging + 16 MiB upload + 16 MiB command margin = 64 MiB.
        let reserve = submit_reserve_bytes(32 * MIB, 16 * MIB, 16 * MIB);
        assert_eq!(reserve, 64 * MIB);
        // 32 GiB GTT heap reserves only the derived unallocated submission headroom (not double-counting driver usage).
        let room = non_device_local_room(32 * GIB, 32 * GIB, GIB, 0, reserve);
        assert_eq!(room.available, 31 * GIB - 64 * MIB);
        assert_eq!(room.effective_budget, 32 * GIB);
        assert_eq!(room.effective_usage, GIB);
        // Lagging kernel heapUsage (0) is overridden by exact tracked_usage.
        assert_eq!(
            non_device_local_room(32 * GIB, 32 * GIB, 0, 31 * GIB, reserve).available,
            GIB - 64 * MIB
        );
        // Once tracked_usage reaches budget - reserve, no more blocks are admitted.
        let exhausted = non_device_local_room(32 * GIB, 32 * GIB, 0, 32 * GIB - 64 * MIB, reserve);
        assert_eq!(exhausted.available, 0);
        // HeapReserve reading preserves the exact headroom reported by non_device_local_room.
        let reading = RefusalReading::HeapReserve {
            heap: 0,
            budget: exhausted.effective_budget,
            usage: exhausted.effective_usage,
            reserve: exhausted.submit_reserve,
        };
        assert_eq!(reading.room(), exhausted.available);
        // Driver budget below raw heap size caps effective budget.
        assert_eq!(
            non_device_local_room(32 * GIB, 24 * GIB, 2 * GIB, 2 * GIB, reserve).available,
            22 * GIB - 64 * MIB
        );
        // Zero reported budget falls back to heap size.
        let larger_reserve = submit_reserve_bytes(32 * MIB, 32 * MIB, 64 * MIB);
        assert_eq!(
            non_device_local_room(8 * GIB, 0, GIB, 0, larger_reserve).available,
            7 * GIB - 128 * MIB
        );
    }

    #[test]
    fn least_object_bounds_object_count_even_when_driver_reports_u32_max() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const GB: u64 = 1_000_000_000;

        // Issue #347: Radeon 780M (8 GB carve-out + 44 GB shared = 52 GB heaps)
        // on AMDVLK advertising maxMemoryAllocationCount = u32::MAX.
        // Previously collapsed to 13 bytes -> 24,576 individual VkDeviceMemory objects.
        let radeon_780m_heaps = 52 * GB;
        let least = least_object_bytes(
            radeon_780m_heaps,
            u64::from(u32::MAX),
            BLOCK_CAP_BYTES,
        );
        assert_eq!(least, radeon_780m_heaps.div_ceil(TARGET_MEMORY_OBJECTS));
        assert!(least > 12 * MIB && least < 14 * MIB, "least={least}");

        // Pairing with seismic_memory::pool::block_bytes for Qwen3.8 Flash Next
        // (1,413,120-byte expert slab, 48 * 512 = 24,576 experts) packs into
        // multi-granule blocks well under 4096 objects, with `absent >= least`.
        let slab = 1_413_120u64;
        let block = seismic_memory::pool::block_bytes(seismic_memory::pool::BlockSizing {
            granule: slab,
            allocations: seismic_topology::NativeAllocations {
                least,
                granularity: 1,
                max_allocation: u64::MAX,
                target_pool_objects: 0,
            },
        })
        .unwrap();
        assert_eq!(block.granules(slab), 9);
        assert_eq!(block.absent, least);
        let blocks_for_whole_bank = (48u64 * 512).div_ceil(block.granules(slab));
        assert!(
            blocks_for_whole_bank < TARGET_MEMORY_OBJECTS,
            "whole bank should take < 4096 blocks, got {blocks_for_whole_bank}"
        );

        // NVIDIA (maxMemoryAllocationCount = 4096) keeps exact heaps / 4096,
        // including on >256 GiB hosts where hard_least > FIRST_BLOCK_BYTES.
        assert_eq!(
            least_object_bytes(118 * GIB, 4096, BLOCK_CAP_BYTES),
            (118 * GIB).div_ceil(4096)
        );
        assert_eq!(
            least_object_bytes(512 * GIB, 4096, BLOCK_CAP_BYTES),
            128 * MIB
        );

        // Huge host (1 TiB heaps) with u32::MAX caps target_least at FIRST_BLOCK_BYTES (64 MiB)
        // so device open never fails `least_object > block_cap` or bloats absent/tables.
        assert_eq!(
            least_object_bytes(1024 * GIB, u64::from(u32::MAX), BLOCK_CAP_BYTES),
            FIRST_BLOCK_BYTES
        );

        // Small max_allocation_bytes caps target_least at block_cap.
        assert_eq!(
            least_object_bytes(512 * GIB, u64::from(u32::MAX), 32 * MIB),
            32 * MIB
        );

        // Small GPU (8 GiB heaps, u32::MAX) scales cleanly to 2 MiB.
        assert_eq!(
            least_object_bytes(8 * GIB, u64::from(u32::MAX), BLOCK_CAP_BYTES),
            2 * MIB
        );

        // Genuinely tiny hardware object_limit still exceeds block_cap so Memory::new rejects it.
        assert!(least_object_bytes(256 * GIB, 100, BLOCK_CAP_BYTES) > BLOCK_CAP_BYTES);

        // Issues #901, #961, #954: Windows WDDM decouples large-pool BDA packing
        // (`target_pool_objects = WDDM_TARGET_POOL_OBJECTS`) from `least_object`:
        // 1. `least_object` stays tight at `heaps / 4096` (5 MiB on 20 GiB 860M,
        //    ~6.55 MiB on 26.18 GiB Arc B370 instead of 53.08 MiB, 4 MiB on 16 GiB
        //    heaps Arc A750 instead of 32 MiB), so small KV/state pools, `absent`
        //    granules, `create_block` soft padding, and `vulkan_non_device_local_submit_reserve`
        //    never inflate 8x.
        // 2. Large finite-capacity expert banks (e.g. #901 Radeon 860M Qwen4-35B-A3B
        //    EQ3: 40 layers x 191 slots = 7,640 granules) still pack under 300 WDDM
        //    BDA objects via `block_bytes_for_capacity(..., Some(cap))`.
        let radeon_860m_heaps = 20 * GIB;
        let wddm_860m_least =
            least_object_bytes(radeon_860m_heaps, u64::from(u32::MAX), BLOCK_CAP_BYTES);
        assert_eq!(wddm_860m_least, 5 * MIB);
        let eq3_granule = 1_294_336u64;
        let wddm_860m_allocs = seismic_topology::NativeAllocations {
            least: wddm_860m_least,
            granularity: 1,
            max_allocation: u64::MAX,
            target_pool_objects: seismic_topology::WDDM_TARGET_POOL_OBJECTS,
        };
        let eq3_cap = 191u64 * 40;
        let eq3_block = seismic_memory::pool::block_bytes_for_capacity(
            seismic_memory::pool::BlockSizing {
                granule: eq3_granule,
                allocations: wddm_860m_allocs,
            },
            Some(eq3_cap),
        )
        .unwrap();
        let eq3_blocks = eq3_cap.div_ceil(eq3_block.granules(eq3_granule));
        assert!(
            eq3_blocks < 300,
            "Windows WDDM 860M Qwen4 EQ3 bank must pack under 300 VkDeviceMemory objects (got {eq3_blocks})"
        );
        assert_eq!(
            eq3_block.absent, wddm_860m_least,
            "absent granule must stay at tight least_object (5 MiB), never inflated to block size"
        );
        // Unbounded / small pools (KV/state pools) stay at tight least_object (~5 MiB).
        let kv_block = seismic_memory::pool::block_bytes(seismic_memory::pool::BlockSizing {
            granule: eq3_granule,
            allocations: wddm_860m_allocs,
        })
        .unwrap();
        assert!(
            kv_block.bytes < 8 * MIB,
            "small/KV pools on WDDM must stay near least_object (5 MiB), got {}",
            kv_block.bytes
        );

        // #961 (@tomzhi Win11 Arc B370, 28,115,214,213 B unified heap):
        // least_object is ~6.55 MiB (NOT 53.08 MiB / 55,656,448 B).
        let arc_b370_heaps: u64 = 28_115_214_213;
        let b370_least = least_object_bytes(arc_b370_heaps, u64::from(u32::MAX), BLOCK_CAP_BYTES);
        assert!(
            b370_least > 6 * MIB && b370_least < 7 * MIB,
            "Arc B370 least_object must be ~6.55 MiB (not 53 MiB), got {b370_least}"
        );
        let b370_kv = seismic_memory::pool::block_bytes(seismic_memory::pool::BlockSizing {
            granule: eq3_granule,
            allocations: seismic_topology::NativeAllocations {
                least: b370_least,
                granularity: 1,
                max_allocation: u64::MAX,
                target_pool_objects: seismic_topology::WDDM_TARGET_POOL_OBJECTS,
            },
        })
        .unwrap();
        assert!(
            b370_kv.bytes < 8 * MIB,
            "Arc B370 non-bank granule_block must stay < 8 MiB (not 55,656,448 B), got {}",
            b370_kv.bytes
        );

        // #954 (Win11 Arc A750: 8 GiB VRAM + 8 GiB shared = 16 GiB total heaps):
        // least_object is 4 MiB (NOT 32 MiB), keeping vulkan_non_device_local_submit_reserve tight.
        let a750_least = least_object_bytes(16 * GIB, u64::from(u32::MAX), BLOCK_CAP_BYTES);
        assert_eq!(a750_least, 4 * MIB);
        assert_eq!(
            seismic_topology::vulkan_non_device_local_submit_reserve(8 * GIB, a750_least),
            40 * MIB,
            "Arc A750 submit reserve must be 40 MiB (not 64 MiB from 32 MiB least_object)"
        );

        // 128 GiB WDDM Strix Halo: least_object = 28 MiB (not 64 MiB); 20,480-granule
        // bank still packs under 512 objects via LARGE_POOL_PACKING_CAP_BYTES (64 MiB).
        let strix_least = least_object_bytes(112 * GIB, u64::from(u32::MAX), BLOCK_CAP_BYTES);
        assert_eq!(strix_least, 28 * MIB);
        let strix_cap = 512u64 * 40;
        let strix_bank = seismic_memory::pool::block_bytes_for_capacity(
            seismic_memory::pool::BlockSizing {
                granule: eq3_granule,
                allocations: seismic_topology::NativeAllocations {
                    least: strix_least,
                    granularity: 1,
                    max_allocation: u64::MAX,
                    target_pool_objects: seismic_topology::WDDM_TARGET_POOL_OBJECTS,
                },
            },
            Some(strix_cap),
        )
        .unwrap();
        assert!(strix_bank.bytes <= FIRST_BLOCK_BYTES);
        assert!(strix_cap.div_ceil(strix_bank.granules(eq3_granule)) < 512);
    }

    #[test]
    fn passable_device_local_block_room_respects_budget_size_and_tracked_usage() {
        const GIB: u64 = 1 << 30;
        // Dual-heap UMA carve-out (8 GiB size, 7.5 GiB WDDM budget):
        let budget = 7 * GIB + 512 * (1 << 20);
        // Empty carve-out admits up to WDDM budget (with reserve = 0).
        assert_eq!(passable_device_local_block_room(8 * GIB, budget, 0, 0, 0), budget);
        // Lagging heapUsage (1 GiB) is overridden by exact tracked_usage (7 GiB).
        assert_eq!(
            passable_device_local_block_room(8 * GIB, budget, GIB, 7 * GIB, 0),
            512 * (1 << 20)
        );
        // Full carve-out returns 0 so passable spill skips directly to shared heap.
        assert_eq!(passable_device_local_block_room(8 * GIB, budget, 0, budget, 0), 0);
        // Budget above heap size is clamped to heap size.
        assert_eq!(passable_device_local_block_room(8 * GIB, 10 * GIB, 2 * GIB, 0, 0), 6 * GIB);
        // Zero budget (e.g. another process owns VRAM) yields 0 -> immediate spill.
        assert_eq!(passable_device_local_block_room(8 * GIB, 0, 0, 0, 0), 0);
        // Unified multi-heap reserve holds back submission headroom before spilling to sibling heap.
        let reserve = 256 * (1 << 20);
        assert_eq!(
            passable_device_local_block_room(8 * GIB, budget, 0, budget - reserve, reserve),
            0
        );
    }

    #[test]
    fn resolve_memory_type_skips_non_storage_type_on_same_heap_and_preserves_kind() {
        use crate::device_info::{MemoryHeap, MemoryLayout, MemoryType};
        const GIB: u64 = 1 << 30;
        // Intel Arc Pro B70 (Mesa ANV BMG): type 0 is compressed DEVICE_LOCAL
        // on heap 0 (bit 0 clear in storage memoryTypeBits), type 1 is
        // uncompressed DEVICE_LOCAL on heap 0 (bit 1 set).
        let layout = MemoryLayout {
            heaps: vec![
                MemoryHeap { bytes: 32 * GIB, device_local: true },
                MemoryHeap { bytes: 64 * GIB, device_local: false },
            ],
            types: vec![
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: true },
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: true },
                MemoryType { heap: 0, device_local: true, host_visible: true, host_coherent: true, host_cached: false, usable: true },
                MemoryType { heap: 1, device_local: false, host_visible: true, host_coherent: true, host_cached: false, usable: true },
                MemoryType { heap: 1, device_local: false, host_visible: true, host_coherent: true, host_cached: true, usable: true },
            ],
        };

        // ANV BMG: kind 0 resolves to memory_type 1 while keeping kind == 0 for store/path accounting.
        let resolved = pool_type(&layout, 0, 0b11110).unwrap();
        assert_eq!(resolved, PoolType { kind: 0, memory_type: 1, heap: 0, mapped: false });

        // Identity fast path when requested bit is set.
        let identity = pool_type(&layout, 1, 0b11110).unwrap();
        assert_eq!(identity, PoolType { kind: 1, memory_type: 1, heap: 0, mapped: false });

        // Superset fallback on same heap: unmappable DL falls back to mappable DL (type 2).
        let rebar = pool_type(&layout, 0, 0b11100).unwrap();
        assert_eq!(rebar, PoolType { kind: 0, memory_type: 2, heap: 0, mapped: true });

        // Upload (uncached mappable) falls back to cached mappable on same heap.
        let upload = pool_type(&layout, 3, 0b10000).unwrap();
        assert_eq!(upload, PoolType { kind: 3, memory_type: 4, heap: 1, mapped: true });

        // Cached mappable refuses to downgrade to uncached mappable.
        assert!(pool_type(&layout, 4, 0b01000).is_err());

        // Never crosses heaps when heap 0 has no allowed memory types.
        assert!(pool_type(&layout, 0, 0b11000).is_err());

        // Staging selection skips incompatible host[0] and picks next compatible host type.
        assert_eq!(select_staging_kind(&layout, &[3, 4], 0b10000), Some(4));
        assert_eq!(select_staging_kind(&layout, &[3, 4], 0b00111), None);

        // Out-of-range kind or zero mask returns Err cleanly.
        assert!(pool_type(&layout, 99, u32::MAX).is_err());
        assert!(pool_type(&layout, 0, 0).is_err());
    }

    #[test]
    fn resolve_memory_type_on_arrow_lake_anv_never_uses_non_coherent_cached_for_mapped() {
        use crate::device_info::{MemoryHeap, MemoryLayout, MemoryType};
        const GIB: u64 = 1 << 30;
        // Intel Arrow Lake / Meteor Lake non-LLC Mesa ANV (#423):
        // type 0 = DL, type 1 = DL|HV|HC (uncached coherent), type 2 = DL|HV|C (non-coherent).
        let layout = MemoryLayout {
            heaps: vec![MemoryHeap { bytes: 24 * GIB, device_local: true }],
            types: vec![
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: true },
                MemoryType { heap: 0, device_local: true, host_visible: true, host_coherent: true, host_cached: false, usable: true },
                MemoryType { heap: 0, device_local: true, host_visible: true, host_coherent: false, host_cached: true, usable: true },
            ],
        };

        let shared = pool_type(&layout, 1, 0b111).unwrap();
        assert_eq!(shared, PoolType { kind: 1, memory_type: 1, heap: 0, mapped: true });

        // Even if type 1's bit is clear, must never fall back to non-coherent type 2.
        assert!(pool_type(&layout, 1, 0b101).is_err());
    }

    /// Regression for Issue #670: Qualcomm Adreno X2-90 exposes 11 memory types
    /// across 3 heaps, with type 0 (`0x0001 = DEVICE_LOCAL`) and type 6
    /// (`0x000f = DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT|HOST_CACHED`) on
    /// heap 0, type 8 (`0x0021 = DEVICE_LOCAL|PROTECTED`) on heap 1, and
    /// storage buffer `memoryTypeBits = 0x41` (permitting ONLY types 0 and 6).
    #[test]
    fn adreno_x2_90_buffer_placement_and_pool_resolution_never_pick_protected_or_disallowed() {
        use crate::device_info::{Allocation, MemoryHeap, MemoryLayout, MemoryType};
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        const ALLOWED_BITS: u32 = 0x41; // bits 0 and 6 only

        // Variant A: heap 1 has protected type 8 (0x0021); heap 2 has non-protected
        // types whose bits are STILL clear in memoryTypeBits = 0x41, exercising BOTH
        // static unusable-flag filtering AND dynamic memoryTypeBits intersection.
        let layout = MemoryLayout {
            heaps: vec![
                MemoryHeap { bytes: 24 * GIB, device_local: true },
                MemoryHeap { bytes: 512 * MIB, device_local: true },
                MemoryHeap { bytes: 256 * MIB, device_local: false },
            ],
            types: vec![
                // 0: heap 0, 0x0001 (DEVICE_LOCAL) - allowed by 0x41
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: true },
                // 1: heap 0, uncached mappable - bit 1 clear in 0x41
                MemoryType { heap: 0, device_local: true, host_visible: true, host_coherent: true, host_cached: false, usable: true },
                // 2: heap 0, non-coherent cached
                MemoryType { heap: 0, device_local: true, host_visible: true, host_coherent: false, host_cached: true, usable: true },
                // 3: heap 0, LAZILY_ALLOCATED
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: false },
                // 4: heap 0, image-only DL - bit 4 clear in 0x41
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: true },
                // 5: heap 0, non-device-local cached mappable - bit 5 clear in 0x41
                MemoryType { heap: 0, device_local: false, host_visible: true, host_coherent: true, host_cached: true, usable: true },
                // 6: heap 0, 0x000f (DL|HV|HC|C) - allowed by 0x41
                MemoryType { heap: 0, device_local: true, host_visible: true, host_coherent: true, host_cached: true, usable: true },
                // 7: heap 0, non-coherent
                MemoryType { heap: 0, device_local: true, host_visible: true, host_coherent: false, host_cached: true, usable: true },
                // 8: heap 1, 0x0021 (DEVICE_LOCAL | PROTECTED)
                MemoryType { heap: 1, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: false },
                // 9: heap 2, statically usable host-visible type, bit 9 CLEAR in 0x41
                MemoryType { heap: 2, device_local: false, host_visible: true, host_coherent: true, host_cached: false, usable: true },
                // 10: heap 2, statically usable cached type, bit 10 CLEAR in 0x41
                MemoryType { heap: 2, device_local: false, host_visible: true, host_coherent: true, host_cached: true, usable: true },
            ],
        };

        // Protected type 8 must NEVER appear in topology kinds.
        let kinds = crate::topology::layout_kinds(&layout);
        assert!(kinds.iter().all(|k| k.id != 8 && k.id != 3));

        // DeviceOnly, Upload, Shared, Words all resolve cleanly against 0x41 without
        // failing on protected heap 1 or on heap 2 whose bits are clear in 0x41.
        let device_placed = seismic_topology::place(&kinds, true, seismic_topology::Contract::DeviceOnly);
        assert!(!device_placed.contains(&8), "protected type 8 must not be placed");
        let device_pool = new_pool(&layout, &device_placed, Charged::Kind, ALLOWED_BITS)
            .expect("DeviceOnly pool must resolve on Adreno X2-90");
        assert!(device_pool.passable.is_empty());
        assert_eq!(device_pool.last, PoolType { kind: 0, memory_type: 0, heap: 0, mapped: false });

        let upload_placed = seismic_topology::place(&kinds, true, seismic_topology::Contract::Upload);
        let upload_pool = new_pool(&layout, &upload_placed, Charged::Kind, ALLOWED_BITS)
            .expect("Upload pool must upgrade to allowed cached mappable type 6 on heap 0");
        assert!(upload_pool.passable.is_empty());
        assert_eq!(upload_pool.last.memory_type, 6);
        assert_eq!(upload_pool.last.heap, 0);
        assert!(upload_pool.last.mapped);

        // Even when Shared picks type 5 (HV|HC|C, device_local=false, bit 5 clear) on heap 0,
        // same-heap superset resolution upgrades cleanly to type 6 (DL|HV|HC|C, bit 6 set).
        let shared_placed = seismic_topology::place(&kinds, true, seismic_topology::Contract::Shared);
        let shared_pool = new_pool(&layout, &shared_placed, Charged::Kind, ALLOWED_BITS)
            .expect("Shared pool must resolve to type 6 on heap 0");
        assert!(shared_pool.passable.is_empty());
        assert_eq!(shared_pool.last.memory_type, 6);
        assert_eq!(shared_pool.last.heap, 0);
        assert!(shared_pool.last.mapped);

        // Staging selects type 6 even if heap 2's cached type 10 appears in host candidates.
        let allocation = Allocation::of(&layout, true);
        assert!(!allocation.device_heaps.contains(&1), "protected heap 1 excluded statically");
        assert_eq!(select_staging_kind(&layout, &allocation.host, ALLOWED_BITS), Some(6));

        // Storage device_heaps dynamically intersects with 0x41, excluding heap 2 as well.
        assert_eq!(
            select_storage_device_heaps(&layout, &allocation.device_heaps, ALLOWED_BITS),
            vec![0]
        );

        // heap_bytes excludes protected-only heap 1 (counts usable heaps 0 and 2 only).
        assert_eq!(heap_bytes(&layout).unwrap(), 24 * GIB + 256 * MIB);
    }

    #[test]
    fn resolve_memory_type_always_rejects_unusable_even_when_bit_is_set() {
        use crate::device_info::{MemoryHeap, MemoryLayout, MemoryType};
        const GIB: u64 = 1 << 30;
        let layout = MemoryLayout {
            heaps: vec![
                MemoryHeap { bytes: 8 * GIB, device_local: true },
                MemoryHeap { bytes: GIB, device_local: true },
            ],
            types: vec![
                // 0: usable DL on heap 0, bit 0 CLEAR
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: true },
                // 1: unusable (e.g. DEVICE_COHERENT_AMD) on heap 0, bit 1 SET
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: false },
                // 2: unusable (PROTECTED) on heap 1, bit 2 SET
                MemoryType { heap: 1, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: false },
                // 3: usable DL on heap 0, bit 3 SET
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: true },
            ],
        };

        // Direct request for protected type 2 fails even when all bits are set.
        assert!(pool_type(&layout, 2, u32::MAX).is_err());

        // Fallback from type 0 skips unusable type 1 (even though bit 1 is set) and picks type 3.
        let resolved = pool_type(&layout, 0, 0b1110).unwrap();
        assert_eq!(resolved, PoolType { kind: 0, memory_type: 3, heap: 0, mapped: false });

        // When only unusable type 1 has its bit set on heap 0, resolution fails cleanly.
        assert!(pool_type(&layout, 0, 0b0010).is_err());

        // Single-kind pool on protected type fails; multi-kind skips protected and keeps usable.
        assert!(resolve_pool_types(&layout, &[2], u32::MAX).is_err());
        assert_eq!(
            resolve_pool_types(&layout, &[2, 3], u32::MAX).unwrap(),
            vec![PoolType { kind: 3, memory_type: 3, heap: 0, mapped: false }]
        );
        // Out-of-range kind always fails immediately even beside a valid kind.
        assert!(resolve_pool_types(&layout, &[3, 99], u32::MAX).is_err());
    }

    #[test]
    fn charged_with_first_avoids_double_charging_own_and_tolerates_padding() {
        const MIB: u64 = 1 << 20;
        let identity = seismic_topology::StoreIdentity::HostRam;
        // Mirrors a tight 16 GB Vulkan store after bank growth: `own` has less
        // free room than the 300 MiB dedicated allocation, while `entry`
        // (`constants_claim`) already covers the full 300 MiB.
        let own_tally = seismic_memory::entry::Tally::limited(identity.clone(), 0);
        let entry_tally = seismic_memory::entry::Tally::limited(identity, 300 * MIB);
        let own: Arc<dyn Entry> = Arc::new(own_tally.clone());
        let entry: Arc<dyn Entry> = Arc::new(entry_tally.clone());
        let change = own.change();

        let (remainder, first) = charge_block_for(
            &change,
            &own,
            &entry,
            None,
            BLOCK_CAP_BYTES,
            300 * MIB,
            1,
        )
        .expect("dedicated block draws directly from entry even with 0 own room");
        assert_eq!(first.bytes(), 300 * MIB);
        assert_eq!(remainder.bytes(), 0);

        let mut holding = Holding::ChargedWithFirst(&change, remainder, first);
        assert_eq!(holding.bytes(), 300 * MIB);
        // Mandatory VkMemoryRequirements::size rounding (e.g. 64 KiB) is
        // recorded on `own` without refusing the already-admitted allocation.
        holding.grow_padding(65_536).unwrap();
        assert_eq!(holding.bytes(), 300 * MIB + 65_536);

        let (Held::Charged(carvable), Some(carved)) = holding.held() else {
            panic!("ChargedWithFirst must yield Held::Charged and Carved");
        };
        assert_eq!(carvable.bytes(), 300 * MIB + 65_536);
        assert_eq!(carvable.uncarved_bytes(), 65_536);
        assert_eq!(carved.bytes(), 300 * MIB);
        assert_eq!(entry_tally.held(), 300 * MIB);
        assert_eq!(own_tally.held(), 65_536);

        // Buffer::drop drops `carved` first, then Block::free releases `carvable`.
        drop(carved);
        assert_eq!(entry_tally.held(), 0);
        assert_eq!(own_tally.held(), 300 * MIB + 65_536);
        carvable.release(&change);
        assert_eq!(own_tally.held(), 0);
        assert_eq!(entry_tally.held(), 0);
    }

    #[test]
    fn charged_with_first_trim_for_room_only_shrinks_uncarved_remainder() {
        const MIB: u64 = 1 << 20;
        let identity = seismic_topology::StoreIdentity::HostRam;
        let own_tally = seismic_memory::entry::Tally::unbounded(identity.clone());
        let entry_tally = seismic_memory::entry::Tally::unbounded(identity);
        let own: Arc<dyn Entry> = Arc::new(own_tally.clone());
        let entry: Arc<dyn Entry> = Arc::new(entry_tally.clone());
        let change = own.change();

        let (mut remainder, first) = charge_block_for(
            &change,
            &own,
            &entry,
            Some(64 * MIB),
            BLOCK_CAP_BYTES,
            4 * MIB,
            1,
        )
        .unwrap();
        assert_eq!(first.bytes(), 4 * MIB);
        assert_eq!(remainder.bytes(), 124 * MIB);

        let total = remainder.bytes() + first.bytes();
        let trim = trim_for_room(total, 4 * MIB, 32 * MIB, false);
        assert_eq!(trim, 124 * MIB);
        remainder.shrink(&change, trim);
        assert_eq!(remainder.bytes(), 0);
        assert_eq!(first.bytes(), 4 * MIB);
        assert_eq!(own_tally.held(), 0);
        assert_eq!(entry_tally.held(), 4 * MIB);

        drop(remainder);
        drop(first);
        assert_eq!(own_tally.held(), 0);
        assert_eq!(entry_tally.held(), 0);
    }

    /// BUG-045 regression test: Windows WDDM Local->NonLocal demotion (or Linux
    /// amdgpu TTM VRAM->GTT eviction) must NOT be hidden as free VRAM when
    /// `heap_budget > device_held`, while normal post-allocation counter lag,
    /// small driver non-local jitter, normal frees, and unified GPUs must never
    /// false-trigger eviction.
    #[test]
    fn detect_local_eviction_catches_wddm_demotion_without_lag_false_positives() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let heap_size = 24 * GIB;
        let heap_budget = 21 * GIB + 600 * MIB;
        let device_held = 20 * GIB + 500 * MIB;
        let non_local_beyond = 100 * MIB;

        // 1. Steady state (`device_usage >= device_held`): zero eviction.
        let steady = detect_local_eviction(
            true,
            device_held,
            device_held + 128 * MIB,
            device_held,
            0,
            non_local_beyond,
            non_local_beyond,
        );
        assert_eq!(steady, LocalEviction { bytes: 0, active: false });
        let steady_room = device_local_heap_room(heap_size, heap_budget, device_held + 128 * MIB, device_held, 0);
        assert_eq!(apply_local_eviction(steady_room, steady), steady_room);

        // 2. WDDM demotes 4.4 GiB of previously-resident `DEVICE_LOCAL` blocks
        //    into Shared GPU memory (`non_local_usage` jumps +4.4 GiB) while
        //    `heap_budget` still sits 1.1 GiB above `device_held`.
        let demoted = 4 * GIB + 400 * MIB;
        let demoted_usage = device_held - demoted;
        let raw_room = device_local_heap_room(heap_size, heap_budget, demoted_usage, device_held, 0);
        assert_eq!(raw_room, GIB + 100 * MIB, "floor alone hides eviction as 1.1 GiB free");
        let wddm_evict = detect_local_eviction(
            true,
            device_held,
            demoted_usage,
            device_held,
            0,
            non_local_beyond + demoted,
            non_local_beyond,
        );
        assert_eq!(wddm_evict, LocalEviction { bytes: demoted, active: true });
        assert_eq!(
            apply_local_eviction(raw_room, wddm_evict),
            0,
            "active WDDM demotion must report 0 free VRAM to force bank shrink"
        );

        // 3. Even if non-local usage did not rise (e.g. paged out / counter
        //    difference), confirmed residency loss alone detects eviction.
        let lost_only = detect_local_eviction(
            true,
            device_held,
            demoted_usage,
            device_held,
            0,
            non_local_beyond,
            non_local_beyond,
        );
        assert_eq!(lost_only, LocalEviction { bytes: demoted, active: true });
        assert_eq!(apply_local_eviction(raw_room, lost_only), 0);

        // 4. Brand-new `DEVICE_LOCAL` block placed directly into Shared GPU
        //    memory (`confirmed_resident` never saw it, `non_local_spill = 256 MiB >= 64 MiB`):
        //    caught immediately by cross-heap spill proof.
        let new_block = 256 * MIB;
        let direct_spill = detect_local_eviction(
            true,
            device_held + new_block,
            device_held,
            device_held,
            0,
            non_local_beyond + new_block,
            non_local_beyond,
        );
        assert_eq!(direct_spill, LocalEviction { bytes: new_block, active: true });
        assert_eq!(apply_local_eviction(raw_room, direct_spill), 0);

        // 5. Post-allocation counter lag (`device_held` grew by +1 GiB, driver
        //    has not reflected it yet in `device_usage`, `confirmed_resident`
        //    still equals prior `device_held`, zero non-local spill): NO eviction!
        let lag_only = detect_local_eviction(
            true,
            device_held + GIB,
            device_held,
            device_held,
            0,
            non_local_beyond,
            non_local_beyond,
        );
        assert_eq!(lag_only, LocalEviction { bytes: 0, active: false });
        assert_eq!(apply_local_eviction(raw_room, lag_only), raw_room);

        // 6. Post-allocation counter lag with minor 20 MiB non-local command-buffer
        //    jitter (`< 64 MiB` threshold): deducts 20 MiB conservatively without
        //    false-zeroing room.
        let minor_jitter = detect_local_eviction(
            true,
            device_held + GIB,
            device_held,
            device_held,
            0,
            non_local_beyond + 20 * MIB,
            non_local_beyond,
        );
        assert_eq!(minor_jitter, LocalEviction { bytes: 20 * MIB, active: false });
        assert_eq!(apply_local_eviction(raw_room, minor_jitter), raw_room - 20 * MIB);

        // 7. Unified GPU (`has_non_local == false`): always zero eviction by construction.
        let unified = detect_local_eviction(
            false,
            device_held,
            demoted_usage,
            device_held,
            0,
            non_local_beyond + demoted,
            non_local_beyond,
        );
        assert_eq!(unified, LocalEviction { bytes: 0, active: false });

        // 8. After bank shrinks by 4.4 GiB (`device_held` and `confirmed_resident`
        //    both drop by 4.4 GiB) and remaining blocks are resident: instant recovery.
        let shrunk_held = device_held - demoted;
        let recovered = detect_local_eviction(
            true,
            shrunk_held,
            shrunk_held,
            shrunk_held,
            0,
            non_local_beyond,
            non_local_beyond,
        );
        assert_eq!(recovered, LocalEviction { bytes: 0, active: false });
        let recovered_room = device_local_heap_room(heap_size, heap_budget, shrunk_held, shrunk_held, 0);
        assert_eq!(apply_local_eviction(recovered_room, recovered), recovered_room);
    }

    /// Regression for #393: on a 2-heap Windows AMD APU (Heap 0 non-device-local
    /// shared Windows RAM + Heap 1 `DEVICE_LOCAL` BIOS carve-out, both in
    /// `device_heaps`), `reconcile_heap_room` MUST deduct `submit_reserve` on the
    /// non-device-local shared heap so `reconcile()` agrees with `block_kinds()`
    /// and never admits bank slots that fail `Contract::Upload` pool allocation,
    /// while leaving `DEVICE_LOCAL` heaps on discrete GPUs untouched.
    #[test]
    fn reconcile_heap_room_deducts_submit_reserve_only_on_non_device_local_unified_heaps() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let submit_reserve = 384 * MIB;

        // 16 GiB Radeon 780M Windows layout: 4 GiB DEVICE_LOCAL carve-out + 6 GiB shared budget.
        let local_budget = crate::HeapBudget { budget: 3800 * MIB, usage: 500 * MIB };
        let shared_budget = crate::HeapBudget { budget: 6 * GIB, usage: 500 * MIB };

        let local_room = reconcile_heap_room(4 * GIB, true, local_budget, 500 * MIB, submit_reserve, 0);
        assert_eq!(
            local_room,
            device_local_heap_room(4 * GIB, local_budget.budget, local_budget.usage, 500 * MIB, 0),
            "discrete DEVICE_LOCAL heaps must not deduct submit_reserve (discrete Vulkan unchanged)"
        );

        let shared_room = reconcile_heap_room(8 * GIB, false, shared_budget, 500 * MIB, submit_reserve, 0);
        let expected_shared = non_device_local_room(
            8 * GIB,
            shared_budget.budget,
            shared_budget.usage,
            500 * MIB,
            submit_reserve,
        )
        .available;
        assert_eq!(
            shared_room, expected_shared,
            "non-device-local shared heap in device_heaps must match non_device_local_room"
        );
        assert_eq!(
            shared_room,
            (6 * GIB - 500 * MIB) - submit_reserve,
            "shared heap room must preserve full submit_reserve so block_kinds never refuses"
        );
    }

    /// Regression for #568 follow-up (Strix Halo Windows 11, AMD VGM = 64 GB):
    /// `heap[0]` host-visible 37.22 GiB (budget 35.35 GiB) + `heap[1]` device-local
    /// 74.43 GiB (budget 70.71 GiB), `dwm.exe` holding 6.2 GiB.
    ///
    /// Verifies three invariants of `reconcile_heaps_headroom`:
    /// 1. When WDDM drops `heap[1]`'s budget below usage (overcommit from `dwm.exe`),
    ///    the excess is deducted from aggregate `left` instead of being masked by
    ///    `saturating_sub(0)`, and `device_local_left == 0`.
    /// 2. When `heap[1]` is full and `heap[0]` has 10 GiB free, `device_local_left == 0`
    ///    (never double-counting `heap[0]` as free dedicated VGM).
    /// 3. Under cross-heap fragmentation (`heap[1] = 180 MiB` free + `heap[0] = 180 MiB`
    ///    free above `submit_reserve`), `max_block_left == 180 MiB < 256 MiB` even though
    ///    aggregate `left == 360 MiB`.
    #[test]
    fn strix_halo_win11_vgm_64gb_reconcile_deducts_overcommit_and_reports_per_heap_bounds() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let heap0_size: u64 = 39_964_672_000; // 37.22 GiB
        let heap0_budget: u64 = 37_956_771_840; // 35.35 GiB
        let heap1_size: u64 = 79_918_604_288; // 74.43 GiB
        let heap1_budget: u64 = 75_924_283_392; // 70.71 GiB
        let dwm_bytes: u64 = 6_657_199_309; // ~6.2 GiB
        let least_object = 32 * MIB;
        let submit_reserve = seismic_topology::vulkan_non_device_local_submit_reserve(
            heap1_size,
            least_object,
        );
        assert_eq!(submit_reserve, 256 * MIB);
        let h0_reserve = unified_non_device_local_submit_reserve(
            true,
            true,
            heap0_size,
            heap0_budget,
            heap1_size,
            least_object,
            submit_reserve,
        );
        assert_eq!(h0_reserve, 512 * MIB);
        let dl_reserve_full = seismic_topology::unified_multi_heap_device_local_reserve(
            heap1_budget,
            heap1_size,
            least_object,
        );
        assert_eq!(dl_reserve_full, 512 * MIB);

        let heaps = vec![
            crate::MemoryHeap { bytes: heap0_size, device_local: false },
            crate::MemoryHeap { bytes: heap1_size, device_local: true },
        ];
        let device_heaps = [1u32, 0u32];

        // 1. WDDM drops heap[1] budget by 6.2 GiB (`dwm.exe`) while heap[1] holds 68.5 GiB
        //    (4 GiB over raw budget, plus its 512 MiB unified multi-heap DL reserve)
        //    and heap[0] still has 5 GiB free above h0_reserve.
        let tightened_heap1_budget = heap1_budget - dwm_bytes;
        let dl_reserve_tight = seismic_topology::unified_multi_heap_device_local_reserve(
            tightened_heap1_budget,
            heap1_size,
            least_object,
        );
        assert_eq!(dl_reserve_tight, 512 * MIB);
        let heap1_overcommit = 4 * GIB;
        let heap1_usage = tightened_heap1_budget + heap1_overcommit;
        let heap0_avail = 5 * GIB;
        let heap0_usage = heap0_budget - h0_reserve - heap0_avail;
        let over = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &[
                crate::HeapBudget { budget: heap0_budget, usage: heap0_usage },
                crate::HeapBudget { budget: tightened_heap1_budget, usage: heap1_usage },
            ],
            &[heap0_usage, heap1_usage],
            submit_reserve,
            true,
            true,
            heap1_size,
            least_object,
            None,
            None,
            0,
            0,
            LocalEviction::default(),
        );
        assert_eq!(over.device_local_left, 0, "overcommitted device-local heap has 0 free");
        assert_eq!(
            over.left,
            heap0_avail - (heap1_overcommit + dl_reserve_tight),
            "device-local overcommit + breached reserve must deduct from aggregate left instead of being masked"
        );
        assert_eq!(over.max_block_left, over.left);

        // 2. heap[1] packed to its safe ceiling (`heap1_budget - dl_reserve_full`, 0 free),
        //    heap[0] has 10 GiB free above h0_reserve: `device_local_left` must be 0
        //    so `heap[0]` is never double-counted as dedicated VGM.
        let heap0_ten_free = heap0_budget - h0_reserve - 10 * GIB;
        let heap1_at_ceiling = heap1_budget - dl_reserve_full;
        let spilled = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &[
                crate::HeapBudget { budget: heap0_budget, usage: heap0_ten_free },
                crate::HeapBudget { budget: heap1_budget, usage: heap1_at_ceiling },
            ],
            &[heap0_ten_free, heap1_at_ceiling],
            submit_reserve,
            true,
            true,
            heap1_size,
            least_object,
            None,
            None,
            0,
            0,
            LocalEviction::default(),
        );
        assert_eq!(spilled.left, 10 * GIB);
        assert_eq!(spilled.device_local_left, 0);
        assert_eq!(spilled.max_block_left, 10 * GIB);

        // 3. Cross-heap fragmentation: 180 MiB left on heap[1] above dl_reserve_full
        //    + 180 MiB left on heap[0] above h0_reserve -> aggregate is 360 MiB (>= 256 MiB),
        //    yet neither heap can fit a single 256 MiB granule_block (`max_block_left == 180 MiB`).
        let sliver = 180 * MIB;
        let frag = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &[
                crate::HeapBudget {
                    budget: heap0_budget,
                    usage: heap0_budget - h0_reserve - sliver,
                },
                crate::HeapBudget {
                    budget: heap1_budget,
                    usage: heap1_budget - dl_reserve_full - sliver,
                },
            ],
            &[
                heap0_budget - h0_reserve - sliver,
                heap1_budget - dl_reserve_full - sliver,
            ],
            submit_reserve,
            true,
            true,
            heap1_size,
            least_object,
            None,
            None,
            0,
            0,
            LocalEviction::default(),
        );
        assert_eq!(frag.left, 2 * sliver);
        assert_eq!(frag.device_local_left, sliver);
        assert_eq!(frag.max_block_left, sliver);
        assert!(
            frag.max_block_left < 256 * MIB,
            "max_block_left ({}) must reject a 256 MiB block under cross-heap fragmentation",
            frag.max_block_left
        );
    }

    /// Regression for Issue #615: Radeon Vega 11 RADV integrated 2-heap APU
    /// (`heap[0]` `dl=false` 4.55 GiB + `heap[1]` `dl=true` 9.10 GiB,
    /// `host_tier_heap = None`, `device_heaps = [1, 0]`).
    ///
    /// Previously `device_local_heap_room()` deducted zero reserve on `heap[1]`
    /// and `device_local_additional_driver_reserve()` returned 0 when
    /// `host_tier_heap.is_none()`, packing `heap[1]` to 99.88%
    /// (`9,088.7 / 9,099.3 MiB`) and starving `amdgpu_cs_ioctl` ->
    /// `VK_ERROR_DEVICE_LOST`.
    #[test]
    fn vega11_2heap_apu_reserves_device_local_submission_headroom_consistently_across_all_paths() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        // Exact Vega 11 RADV geometry from #615:
        // heap[0]: dl=false 4.55 GiB, heap[1]: dl=true 9.10 GiB (9,099.3 MiB budget).
        let heap0_size: u64 = 4_885_526_528; // ~4.55 GiB
        let heap1_size: u64 = 9_771_053_056; // ~9.10 GiB
        let heap1_budget: u64 = 9_541_304_320; // ~9,099.3 MiB
        let least_object: u64 = (heap0_size + heap1_size).div_ceil(TARGET_MEMORY_OBJECTS);
        let submit_reserve = seismic_topology::vulkan_non_device_local_submit_reserve(
            heap1_size,
            least_object,
        );
        let dl_reserve = unified_device_local_submit_reserve(
            true,
            heap1_size,
            heap1_budget,
            heap1_size,
            least_object,
        );
        assert_eq!(
            dl_reserve,
            seismic_topology::unified_multi_heap_device_local_reserve(
                heap1_budget,
                heap1_size,
                least_object,
            )
        );
        assert!(
            (256 * MIB..=512 * MIB).contains(&dl_reserve),
            "Vega 11 heap[1] reserve should keep ~284 MiB free for amdgpu_cs_ioctl, got {dl_reserve}"
        );

        let heaps = vec![
            crate::MemoryHeap { bytes: heap0_size, device_local: false },
            crate::MemoryHeap { bytes: heap1_size, device_local: true },
        ];
        let device_heaps = [1u32, 0u32];

        // 1. At 8.0 GiB used on heap[1] and 512 MiB used on heap[0]:
        //    reconcile_heaps_headroom, device_local_heap_room, passable_device_local_block_room,
        //    and coherent_device_local_block_room (candidate_block_room math) all agree byte-for-byte.
        let h1_used = 8 * GIB;
        let h0_used = 512 * MIB;
        let budgets = [
            crate::HeapBudget { budget: heap0_size, usage: h0_used },
            crate::HeapBudget { budget: heap1_budget, usage: h1_used },
        ];
        let held = [h0_used, h1_used];
        let rec = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &budgets,
            &held,
            submit_reserve,
            true,
            false,
            heap1_size,
            least_object,
            None,
            None,
            0,
            0,
            LocalEviction::default(),
        );
        let dl_room = device_local_heap_room(heap1_size, heap1_budget, h1_used, h1_used, dl_reserve);
        let passable_room =
            passable_device_local_block_room(heap1_size, heap1_budget, h1_used, h1_used, dl_reserve);
        let candidate_room = coherent_device_local_block_room(
            heap1_size,
            heap1_budget,
            h1_used,
            h1_used,
            h0_used + h1_used,
            h0_used + h1_used,
            0,
            0,
            0,
            dl_reserve,
        );
        let h0_reserve = unified_non_device_local_submit_reserve(
            true,
            false,
            heap0_size,
            heap0_size,
            heap1_size,
            least_object,
            submit_reserve,
        );
        let h0_room = non_device_local_room(heap0_size, heap0_size, h0_used, h0_used, h0_reserve).available;
        assert_eq!(rec.device_local_left, dl_room);
        assert_eq!(passable_room, dl_room);
        assert_eq!(candidate_room, dl_room);
        assert_eq!(rec.left, dl_room + h0_room);
        assert_eq!(dl_room, heap1_budget - dl_reserve - h1_used);

        // 2. When heap[1] reaches its safe ceiling (`heap1_budget - dl_reserve`),
        //    admissible room on heap[1] is 0 so new blocks spill cleanly to heap[0]
        //    instead of packing heap[1] to 99.88% (`9,088.7 / 9,099.3 MiB`).
        let at_ceiling = heap1_budget - dl_reserve;
        assert_eq!(
            device_local_heap_room(heap1_size, heap1_budget, at_ceiling, at_ceiling, dl_reserve),
            0
        );
        assert_eq!(
            passable_device_local_block_room(heap1_size, heap1_budget, at_ceiling, at_ceiling, dl_reserve),
            0
        );
        // If usage somehow hits 99.88% (`9,088.7 MiB` of `9,099.3 MiB`), `reconcile`
        // reports 0 free on heap[1] AND deducts the breached reserve (`excess`) from
        // aggregate `left` so elastic banks shrink back below the safe ceiling.
        let packed_99_88 = 9_530_190_000; // ~9,088.7 MiB
        let over_rec = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &[
                crate::HeapBudget { budget: heap0_size, usage: h0_used },
                crate::HeapBudget { budget: heap1_budget, usage: packed_99_88 },
            ],
            &[h0_used, packed_99_88],
            submit_reserve,
            true,
            false,
            heap1_size,
            least_object,
            None,
            None,
            0,
            0,
            LocalEviction::default(),
        );
        let breached = packed_99_88 - at_ceiling;
        assert_eq!(over_rec.device_local_left, 0);
        assert_eq!(over_rec.left, h0_room - breached);

        // 3. Peak-to-dip driver overhead (`peak_driver - live_driver`) is ALSO
        //    preserved on multi-heap unified APUs so transient driver dips never
        //    eat into heap[1]'s reserve.
        let peak_driver = 96 * MIB;
        let live_driver = 32 * MIB;
        let dip_candidate = coherent_device_local_block_room(
            heap1_size,
            heap1_budget,
            h1_used + live_driver,
            h1_used,
            h0_used + h1_used + live_driver,
            h0_used + h1_used,
            0,
            peak_driver,
            peak_driver,
            dl_reserve,
        );
        let dip_rec = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &[
                crate::HeapBudget { budget: heap0_size, usage: h0_used },
                crate::HeapBudget { budget: heap1_budget, usage: h1_used + live_driver },
            ],
            &[h0_used, h1_used],
            submit_reserve,
            true,
            false,
            heap1_size,
            least_object,
            None,
            None,
            0,
            peak_driver - live_driver,
            LocalEviction::default(),
        );
        assert_eq!(dip_candidate, heap1_budget - dl_reserve - h1_used - peak_driver);
        assert_eq!(dip_rec.device_local_left, dip_candidate);

        // 4. Discrete GPU (`unified_multi_heap = false`, single `DEVICE_LOCAL` heap)
        //    keeps `dl_reserve == 0` (strict upgrade, discrete GPUs unchanged).
        assert_eq!(
            unified_device_local_submit_reserve(false, 24 * GIB, 24 * GIB, 24 * GIB, 8 * MIB),
            0
        );
    }

    /// Regression for Issue #612 (32 GiB Linux Radeon 780M APU, 512 MiB BIOS VRAM
    /// + 15.75 GiB `amdgpu` GTT = 16.25 GiB DRM TTM pool):
    /// 1. When Mesa RADV exposes overlapping APU heaps (`heap[0]` 15.75 GiB GTT +
    ///    `heap[1]` 16.25 GiB VRAM+GTT = 32 GiB raw sum) backed by one 16.25 GiB
    ///    kernel TTM pool, `reconcile_heaps_headroom` and `aggregate_pool_room`
    ///    bound free headroom by `drm_cap - reserve - total_usage` (~1.75 GiB
    ///    when 14 GiB is allocated on `heap[1]`), never reporting 15.75 GiB
    ///    phantom spill room on `heap[0]`.
    /// 2. When a small-carveout APU exposes disjoint 512 MiB VRAM + 15.75 GiB GTT,
    ///    `unified_non_device_local_submit_reserve` keeps ~504 MiB free on GTT
    ///    (instead of collapsing to 22 MiB from `512 MiB / 1024`).
    #[test]
    fn radeon_780m_linux_overlapping_and_small_carveout_heaps_enforce_drm_cap_and_gtt_reserve() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let drm_cap = 16 * GIB + 256 * MIB; // 512 MiB VRAM + 15.75 GiB GTT
        let gtt_size = 15 * GIB + 768 * MIB;
        let least_object = 16 * MIB;

        // Case 1: Overlapping RADV heaps `[15.75 GiB, 16.25 GiB]` over shared 16.25 GiB TTM pool.
        let overlap_heaps = vec![
            crate::MemoryHeap { bytes: gtt_size, device_local: false },
            crate::MemoryHeap { bytes: drm_cap, device_local: true },
        ];
        let device_heaps = [1u32, 0u32];
        let base_submit = seismic_topology::vulkan_non_device_local_submit_reserve(drm_cap, least_object);
        let h1_used = 14 * GIB;
        let budgets = [
            crate::HeapBudget { budget: gtt_size, usage: 0 },
            crate::HeapBudget { budget: drm_cap, usage: h1_used },
        ];
        let held = [0u64, h1_used];
        let drm_sample = DrmPoolSample {
            vram_total: 512 * MIB,
            vram_used: 512 * MIB,
            gtt_total: gtt_size,
            gtt_used: h1_used - 512 * MIB,
        };
        let rec = reconcile_heaps_headroom(
            &device_heaps,
            &overlap_heaps,
            &budgets,
            &held,
            base_submit,
            true,
            false,
            drm_cap,
            least_object,
            Some(drm_sample),
            None,
            0,
            0,
            LocalEviction::default(),
        );
        let (agg_room, agg_usage, agg_reserve) = drm_pool_room(
            Some(drm_sample),
            &device_heaps,
            &held,
            drm_cap,
            least_object,
        )
        .expect("aggregate DRM cap active");
        assert_eq!(agg_usage, 14 * GIB);
        assert_eq!(agg_reserve, 512 * MIB);
        assert_eq!(agg_room, drm_cap - 512 * MIB - 14 * GIB);
        assert_eq!(rec.left, agg_room, "overlapping RADV heaps must never sum past DRM TTM cap");
        assert_eq!(rec.max_block_left, agg_room);
        assert_eq!(rec.device_local_left, 0, "full 512 MiB BIOS VRAM must report 0 device_local_left");

        // At 15.75 GiB used on heap[1], spilling to heap[0] must see 0 aggregate TTM room.
        let full_usage = drm_cap - 512 * MIB;
        let full_drm = DrmPoolSample {
            vram_total: 512 * MIB,
            vram_used: 512 * MIB,
            gtt_total: gtt_size,
            gtt_used: full_usage - 512 * MIB,
        };
        let (full_agg_room, _, _) = drm_pool_room(
            Some(full_drm),
            &device_heaps,
            &[0, full_usage],
            drm_cap,
            least_object,
        )
        .unwrap();
        assert_eq!(full_agg_room, 0, "packed TTM pool must refuse heap[0] spill");

        // Case 2: Disjoint 512 MiB BIOS VRAM + 15.75 GiB GTT.
        let small_vram = 512 * MIB;
        let tiny_base_submit =
            seismic_topology::vulkan_non_device_local_submit_reserve(small_vram, least_object);
        assert_eq!(tiny_base_submit, 34 * MIB, "legacy formula collapses to 34 MiB on 512 MiB VRAM");
        let gtt_reserve = unified_non_device_local_submit_reserve(
            true,
            false,
            gtt_size,
            gtt_size,
            small_vram,
            least_object,
            tiny_base_submit,
        );
        assert_eq!(
            gtt_reserve,
            gtt_size / 32,
            "unified multi-heap GTT must keep ~504 MiB free for amdgpu TTM/compositor"
        );
        assert!(gtt_reserve >= 500 * MIB);
        // Discrete GPU keeps the legacy base_submit unchanged.
        assert_eq!(
            unified_non_device_local_submit_reserve(
                false,
                false,
                gtt_size,
                gtt_size,
                small_vram,
                least_object,
                tiny_base_submit,
            ),
            tiny_base_submit
        );
        // Issue #901 + #355: Windows WDDM unified APU (`is_wddm = true`) keeps
        // full `wddm_non_local_reserve` on smaller budgets (`5.47 GiB` -> `326 MiB`),
        // and caps at `512 MiB` (`UNIFIED_MULTI_HEAP_WDDM_SHARED_RESERVE_MAX`) on
        // 16+ GiB shared heaps so it does not double-reserve an extra 512 MiB on
        // top of `windows_uma_bank_reserve` (1-2 GiB).
        let win_860m_h0_budget: u64 = 5_467_789_824;
        let win_860m_reserve = unified_non_device_local_submit_reserve(
            true,
            true,
            16 * GIB,
            win_860m_h0_budget,
            4 * GIB,
            5 * MIB,
            seismic_topology::vulkan_non_device_local_submit_reserve(4 * GIB, 5 * MIB),
        );
        assert_eq!(
            win_860m_reserve,
            seismic_topology::wddm_non_local_reserve(win_860m_h0_budget)
        );
        assert!(
            win_860m_reserve >= 325 * MIB,
            "Windows WDDM 860M shared heap 0 must reserve full wddm_non_local_reserve (~326 MiB), got {win_860m_reserve}"
        );
        let win_32g_h0_reserve = unified_non_device_local_submit_reserve(
            true,
            true,
            16 * GIB,
            16 * GIB,
            4 * GIB,
            6 * MIB,
            seismic_topology::vulkan_non_device_local_submit_reserve(4 * GIB, 6 * MIB),
        );
        assert_eq!(
            win_32g_h0_reserve,
            512 * MIB,
            "Windows WDDM 32 GiB APU shared heap 0 must cap submit reserve at 512 MiB rather than stacking 1 GiB atop windows_uma_bank_reserve"
        );
    }

    /// Issue #568: a same-store ledger refusal or `VK_ERROR_OUT_OF_HOST_MEMORY`
    /// (`RefusalReading::Host`) on a preferred `DEVICE_LOCAL` candidate must
    /// short-circuit immediately instead of falling through to host-backed
    /// `heap[0]` (`dl=false`), while distinct-store discrete spill and pure
    /// `DEVICE_LOCAL` exhaustion still fall through.
    #[test]
    fn passable_candidate_refusal_short_circuits_same_store_and_host_oom() {
        assert!(
            !should_fallback_on_charge_refusal(false),
            "same-store unified ledger refusal must not fall through to heap[0]"
        );
        assert!(
            should_fallback_on_charge_refusal(true),
            "distinct-store discrete VRAM refusal may still fall through to host tier"
        );

        let host_oom = ExecutionError::DeviceRefused {
            required: 16 << 20,
            reading: RefusalReading::Host,
        };
        assert!(
            !should_fallback_on_block_error(&host_oom),
            "VK_ERROR_OUT_OF_HOST_MEMORY must abort immediately instead of retrying host-backed heap[0]"
        );
        let fatal = ExecutionError::AllocationFailed("device lost".into());
        assert!(!should_fallback_on_block_error(&fatal));

        let device_oom = ExecutionError::DeviceRefused {
            required: 16 << 20,
            reading: RefusalReading::HeapReserve {
                heap: 1,
                budget: 96 << 30,
                usage: 95 << 30,
                reserve: 512 << 20,
            },
        };
        assert!(
            should_fallback_on_block_error(&device_oom),
            "pure DEVICE_LOCAL heap exhaustion may still fall through to next candidate"
        );
        let heap_budget = ExecutionError::DeviceRefused {
            required: 16 << 20,
            reading: RefusalReading::HeapBudget {
                budget: 96 << 30,
                usage: 96 << 30,
            },
        };
        assert!(should_fallback_on_block_error(&heap_budget));
    }

    /// Issue #676: Vulkan suballocations carved from a shared block must never
    /// share a 256-byte cache-line granule (even for tiny host-shared buffers
    /// like 104-byte `RoundList`s, and across alloc/free/reuse cycles), so
    /// concurrent GPU writes to one buffer cannot overwrite neighbouring
    /// CPU-written buffers on non-coherent GPU caches.
    #[test]
    fn suballocations_isolate_cache_lines_across_alloc_and_reuse() {
        assert_eq!(MINIMUM_ALIGNMENT, 256);
        let block = block(4096);
        // Simulate three consecutive 104-byte `RoundList` buffers (LANDING_ENTRY(4) = 26 i32s).
        let r0 = range(&block, 104);
        let r1 = range(&block, 104);
        let r2 = range(&block, 104);
        assert_eq!(r0.offset, 0);
        assert_eq!(r1.offset, 256);
        assert_eq!(r2.offset, 512);
        // A tiny 1-byte allocation must NOT land in `[104, 256)` (tail of `r0`'s granule).
        let tiny = range(&block, 1);
        assert_eq!(tiny.offset, 768);
        // Freeing `r1` returns `[256, 512)` cleanly without disturbing `r0` or `r2`.
        assert!(!block.give(r1.offset, r1.bytes));
        let reused = range(&block, 16);
        assert_eq!(reused.offset, 256);
        // Freeing every range empties the block completely.
        assert!(!block.give(r0.offset, r0.bytes));
        assert!(!block.give(reused.offset, reused.bytes));
        assert!(!block.give(r2.offset, r2.bytes));
        assert!(block.give(tiny.offset, tiny.bytes));
    }

    /// Regression for Issue #893 (AMD Ryzen 7 5825U / RADV RENOIR, 512 MiB BIOS
    /// VRAM carve-out + 48–56 GiB GTT):
    /// Mesa RADV artificially splits `VRAM + GTT` into 1/3 (`heap[0]`, `dl=false`,
    /// `HOST_CACHED` `memory_type=5`) and 2/3 (`heap[1]`, `dl=true`), while
    /// `VK_EXT_memory_budget` reports combined GTT usage (`21.37 GB`) in
    /// `heap[0].usage`, exceeding `heap[0].size` (`20.22 GB`) even though
    /// `heap[0].tracked` is only `~1 GB` and >30 GB of GTT is genuinely free.
    ///
    /// Verifies BOTH the primary live DRM sysfs path AND the non-sysfs fallback:
    /// 1. With live `DrmPoolSample`: `heap[0]` sees full kernel GTT headroom
    ///    (~38 GB), `reconcile_heaps_headroom` reports full unified headroom with
    ///    zero phantom `heap[0]` excess, and `DriverMemory` settles over `heap[1]`
    ///    alone (~8 MB, never 20 GB).
    /// 2. When GTT genuinely fills near `gtt_total`, `heap[0]` refuses cleanly.
    /// 3. Without `DrmPoolSample` (e.g. restricted container): `heap[0]` sees
    ///    fallback headroom bounded by `heap[1]`'s free budget without
    ///    double-counting aggregate headroom or poisoning `DriverMemory`, and
    ///    drops to 0 when `heap[1]` is exhausted.
    #[test]
    fn renoir_radv_apu_heap0_exceeding_one_third_split_admits_via_drm_gtt_and_fallback() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // Exact Case 2 numbers from #893 (56 GiB GTT + 512 MiB VRAM = 56.5 GiB).
        let vram_total = 512 * MIB;
        let gtt_total = 56 * GIB;
        let heap0_size: u64 = 20_222_136_320;
        let heap1_size: u64 = 40_444_276_736;
        let heap0_usage: u64 = 21_367_877_632; // > heap0_size!
        let heap0_tracked: u64 = 1_011_341_824;
        let heap1_budget: u64 = 27_528_069_120;
        let heap1_usage: u64 = 5_829_656_576;
        let heap1_tracked: u64 = 5_821_503_264;
        let least_object: u64 = 14_811_136;

        let heaps = vec![
            crate::MemoryHeap { bytes: heap0_size, device_local: false },
            crate::MemoryHeap { bytes: heap1_size, device_local: true },
        ];
        let device_heaps = [1u32, 0u32];
        let budgets = [
            crate::HeapBudget { budget: heap0_size, usage: heap0_usage },
            crate::HeapBudget { budget: heap1_budget, usage: heap1_usage },
        ];
        let held = [heap0_tracked, heap1_tracked];
        let base_submit =
            seismic_topology::vulkan_non_device_local_submit_reserve(heap1_size, least_object);

        // 1. Primary path: live Linux amdgpu DRM sysfs sample.
        let drm = DrmPoolSample {
            vram_total,
            vram_used: vram_total,
            gtt_total,
            gtt_used: heap0_usage,
        };
        let (h0_room, backed_by_dl) = unified_non_device_local_room(
            true,
            false,
            heap0_size,
            budgets[0],
            heap0_tracked,
            heap1_size,
            least_object,
            base_submit,
            Some(drm),
            0,
        );
        assert!(!backed_by_dl);
        assert_eq!(h0_room.excess, 0);
        assert_eq!(h0_room.submit_reserve, 512 * MIB);
        assert_eq!(h0_room.available, gtt_total - 512 * MIB - heap0_usage);
        assert!(
            h0_room.available > 35 * GIB,
            "heap[0] HOST_CACHED must see >35 GiB free GTT instead of refusing 24 B / 16 KiB"
        );
        assert!(admit_last_pool_candidate(16_384, h0_room.available, Some((0, h0_room)), false).is_ok());

        let rec = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &budgets,
            &held,
            base_submit,
            true,
            false,
            heap1_size,
            least_object,
            Some(drm),
            None,
            0,
            0,
            LocalEviction::default(),
        );
        let (expected_pool, _, _) =
            drm_pool_room(Some(drm), &device_heaps, &held, heap1_size, least_object).unwrap();
        assert_eq!(rec.left, expected_pool);
        assert_eq!(rec.max_block_left, expected_pool);
        assert_eq!(rec.device_local_left, 0, "full 512 MiB BIOS VRAM reports 0 dedicated free");

        // DriverMemory settles over `driver_heaps = [1]` -> exact ~8.15 MB overhead,
        // never ~20 GB from kernel-wide GTT in heap[0].usage.
        let (drv_usage, drv_held) =
            driver_settle_inputs(&[1], &heaps, &budgets, &held, true);
        let settled = settle(drv_usage, drv_held, 0, 0);
        assert_eq!(settled.driver, heap1_usage - heap1_tracked);
        assert!(settled.driver < 16 * MIB);

        // 2. Genuine GTT exhaustion (55.6 GiB used of 56 GiB GTT) MUST still refuse.
        let exhausted_drm = DrmPoolSample {
            vram_total,
            vram_used: vram_total,
            gtt_total,
            gtt_used: gtt_total - 400 * MIB,
        };
        let (tight_h0, _) = unified_non_device_local_room(
            true,
            false,
            heap0_size,
            budgets[0],
            heap0_tracked,
            heap1_size,
            least_object,
            base_submit,
            Some(exhausted_drm),
            0,
        );
        assert_eq!(tight_h0.available, 0);
        assert!(admit_last_pool_candidate(16_384, tight_h0.available, Some((0, tight_h0)), false).is_err());

        // 3. Fallback without DRM sysfs (e.g. container without /sys/bus/pci):
        //    heap[0] usage > heap[0] size with healthy sibling heap[1] admits
        //    without double-counting heap[0] on top of heap[1] or poisoning DriverMemory.
        let dl_avail = unified_device_local_avail(
            &device_heaps,
            &heaps,
            &budgets,
            &held,
            heap1_size,
            least_object,
        );
        assert!(dl_avail > 19 * GIB);
        let (fb_h0, fb_backed_by_dl) = unified_non_device_local_room(
            true,
            false,
            heap0_size,
            budgets[0],
            heap0_tracked,
            heap1_size,
            least_object,
            base_submit,
            None,
            dl_avail,
        );
        assert!(fb_backed_by_dl);
        assert_eq!(fb_h0.excess, 0);
        assert_eq!(
            fb_h0.available,
            (heap0_size - 512 * MIB - heap0_tracked).min(dl_avail)
        );
        let fb_rec = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &budgets,
            &held,
            base_submit,
            true,
            false,
            heap1_size,
            least_object,
            None,
            None,
            0,
            0,
            LocalEviction::default(),
        );
        assert_eq!(
            fb_rec.left, dl_avail,
            "fallback must not subtract phantom heap[0] excess or double-count heap[0] + heap[1]"
        );
        let (fb_drv_usage, fb_drv_held) =
            driver_settle_inputs(&device_heaps, &heaps, &budgets, &held, true);
        assert_eq!(settle(fb_drv_usage, fb_drv_held, 0, 0).driver, heap1_usage - heap1_tracked);

        // When sibling heap[1] IS exhausted (dl_avail == 0), fallback refuses heap[0] too.
        let (empty_fb, empty_backed) = unified_non_device_local_room(
            true,
            false,
            heap0_size,
            budgets[0],
            heap0_tracked,
            heap1_size,
            least_object,
            base_submit,
            None,
            0,
        );
        assert!(!empty_backed);
        assert_eq!(empty_fb.available, 0);
    }

    /// Regression for Issue #865 (AMD Radeon 780M iGPU, 4 GiB BIOS VRAM carve-out,
    /// 13.34 GiB GTT = 17.34 GiB pool, 26 GiB Linux RAM, desktop running GNOME /
    /// Xwayland / Brave / WebKit sharing the same GTT+VRAM pool):
    ///
    /// Previously `aggregate_pool_room` only summed this process's per-process
    /// `heapUsage` (~13.71 GiB), completely ignoring ~2.19 GiB of competing
    /// desktop GPU occupancy in `mem_info_vram_used + mem_info_gtt_used` and
    /// reporting `device_local_left` from RADV's 11.56 GiB `heap[1]` instead of
    /// true free BIOS VRAM (`0.10 GiB`), letting a large prefill spike exhaust
    /// kernel TTM and trigger `amdgpu_vm_validate() failed`.
    #[test]
    fn radeon_780m_desktop_drm_pool_counts_competing_processes_and_bounds_bios_vram() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        let vram_total = 4 * GIB;
        let gtt_total = 13 * GIB + 348 * MIB; // ~13.34 GiB
        let pool_total = vram_total + gtt_total; // ~17.34 GiB
        let heap0_size = pool_total / 3;
        let heap1_size = pool_total - heap0_size;
        let least_object = pool_total.div_ceil(TARGET_MEMORY_OBJECTS);
        let base_submit =
            seismic_topology::vulkan_non_device_local_submit_reserve(heap1_size, least_object);

        let heaps = vec![
            crate::MemoryHeap { bytes: heap0_size, device_local: false },
            crate::MemoryHeap { bytes: heap1_size, device_local: true },
        ];
        let device_heaps = [1u32, 0u32];

        // Magnitude holds 13.71 GiB (14,036 MiB) split across heap[1] (10 GiB
        // within its 11.56 GiB 2/3 split) and heap[0] (3,796 MiB spilled into
        // GTT); desktop apps (Brave, GNOME, Xwayland, WebKit) hold another
        // ~2.19 GiB -> kernel sees 3.90 / 4.00 GiB VRAM used and 12.00 / 13.34 GiB
        // GTT used (only 1.44 GiB total free!).
        let own_h1 = 10 * GIB;
        let own_h0 = 3_796 * MIB;
        let held = [own_h0, own_h1];
        let budgets = [
            crate::HeapBudget { budget: heap0_size, usage: own_h0 },
            crate::HeapBudget { budget: heap1_size, usage: own_h1 },
        ];
        let drm_idle = DrmPoolSample {
            vram_total,
            vram_used: 3 * GIB + 920 * MIB, // 3.90 GiB (only 104 MiB free!)
            gtt_total,
            gtt_used: 12 * GIB, // 1.34 GiB GTT free
        };
        let rec = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &budgets,
            &held,
            base_submit,
            true,
            false,
            heap1_size,
            least_object,
            Some(drm_idle),
            None,
            0,
            0,
            LocalEviction::default(),
        );
        let kernel_free = pool_total - drm_idle.used_bytes();
        assert_eq!(
            rec.left,
            kernel_free - 512 * MIB,
            "live DRM usage must reflect competing desktop GPU usage (~0.94 GiB left, not ~3.13 GiB)"
        );
        assert_eq!(
            rec.device_local_left,
            vram_total - drm_idle.vram_used,
            "device_local_left must be bounded by true free BIOS VRAM (104 MiB), never GTT"
        );

        // When a prefill or desktop spike pushes kernel VRAM + GTT within the
        // 512 MiB TTM reserve (e.g. 0.40 GiB left), pool room drops to 0 so
        // non-mandatory allocations refuse cleanly before amdgpu_vm_validate() fails.
        let drm_squeezed = DrmPoolSample {
            vram_total,
            vram_used: 3 * GIB + 980 * MIB,
            gtt_total,
            gtt_used: gtt_total - 360 * MIB,
        };
        let (squeezed_room, _, _) =
            drm_pool_room(Some(drm_squeezed), &device_heaps, &held, heap1_size, least_object)
                .unwrap();
        assert_eq!(squeezed_room, 0, "TTM within 512 MiB reserve must report 0 admissible room");

        // Dynamic gtt_total growth (13.34 GiB -> 14.32 GiB as observed in #865)
        // is reflected immediately on the next sample without reopening the device.
        let drm_grown = DrmPoolSample {
            gtt_total: 14 * GIB + 328 * MIB,
            ..drm_idle
        };
        let (grown_room, _, _) =
            drm_pool_room(Some(drm_grown), &device_heaps, &held, heap1_size, least_object)
                .unwrap();
        assert_eq!(
            grown_room,
            (drm_grown.total_bytes() - 512 * MIB) - drm_grown.used_bytes()
        );
    }

    /// Windows 11 Intel Arc B390 / Lunar Lake / Arrow Lake unified Vulkan:
    /// `igvk64.dll` reports `heap[0] = 19,324,372,377` (57% Shared GPU Memory
    /// Override) and `VK_EXT_memory_budget = 18,447,235,161` (~17.18 GiB), while
    /// WDDM hard-cliffs with `VK_ERROR_DEVICE_LOST` at `50% RAM + 128 MiB`
    /// (`16.125 GiB`). Enforcing topology's `unified_heap_cap` (`17,085,421,568`,
    /// `15.912 GiB`) inside `reconcile_heaps_headroom` and `unified_heap_cap_room`
    /// keeps both `reconcile_driver_memory()` and `unified_heap_headroom()`
    /// bounded below the WDDM cliff, respects tighter live `VK_EXT_memory_budget`
    /// drops from external GPU apps, and preserves full Strix Halo BIOS carve-outs.
    #[test]
    fn windows_wddm_unified_heap_cap_bounds_overreported_budget_and_preserves_carveouts() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        let b390_heap_size: u64 = 19_324_372_377; // 57% of 33,902,407,680
        let b390_vk_budget: u64 = 18_447_235_161; // ~17.180 GiB
        let b390_wddm_cap: u64 = (128 * MIB) + (33_902_407_680 / 2); // 17,085,421,568 (~15.912 GiB)
        let heaps = vec![crate::MemoryHeap { bytes: b390_heap_size, device_local: true }];
        let device_heaps = [0u32];
        let least_object = b390_heap_size.div_ceil(TARGET_MEMORY_OBJECTS);
        let base_submit =
            seismic_topology::vulkan_non_device_local_submit_reserve(b390_heap_size, least_object);

        // 1. Under load (15.0 GiB allocated): VK_EXT_memory_budget still claims
        //    ~2.18 GiB free, but unified_heap_cap bounds all three headroom
        //    readings to `b390_wddm_cap - usage` (~0.912 GiB).
        let used_15g = 15 * GIB;
        let budgets = [crate::HeapBudget { budget: b390_vk_budget, usage: used_15g }];
        let held = [used_15g];
        let rec = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &budgets,
            &held,
            base_submit,
            false,
            true,
            b390_heap_size,
            least_object,
            None,
            Some(b390_wddm_cap),
            0,
            0,
            LocalEviction::default(),
        );
        let expected_left = b390_wddm_cap - used_15g;
        assert_eq!(rec.left, expected_left);
        assert_eq!(rec.device_local_left, expected_left);
        assert_eq!(rec.max_block_left, expected_left);
        assert_eq!(
            unified_heap_cap_room(Some(b390_wddm_cap), &device_heaps, &budgets, &held),
            Some((expected_left, used_15g))
        );

        // 2. At or above the WDDM cap (15.912 GiB), headroom drops to 0 even
        //    though VK_EXT_memory_budget still advertises >1.2 GiB free.
        let at_cap = b390_wddm_cap;
        let budgets_at_cap = [crate::HeapBudget { budget: b390_vk_budget, usage: at_cap }];
        let held_at_cap = [at_cap];
        let rec_at_cap = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &budgets_at_cap,
            &held_at_cap,
            base_submit,
            false,
            true,
            b390_heap_size,
            least_object,
            None,
            Some(b390_wddm_cap),
            0,
            0,
            LocalEviction::default(),
        );
        assert_eq!(rec_at_cap.left, 0);
        assert_eq!(rec_at_cap.device_local_left, 0);
        assert_eq!(rec_at_cap.max_block_left, 0);

        // 3. When external GPU usage squeezes VK_EXT_memory_budget BELOW the
        //    WDDM cap (e.g. 15.5 GiB budget), the tighter live budget wins.
        let squeezed_budget = 15 * GIB + 512 * MIB;
        let budgets_squeezed = [crate::HeapBudget { budget: squeezed_budget, usage: used_15g }];
        let rec_squeezed = reconcile_heaps_headroom(
            &device_heaps,
            &heaps,
            &budgets_squeezed,
            &held,
            base_submit,
            false,
            true,
            b390_heap_size,
            least_object,
            None,
            Some(b390_wddm_cap),
            0,
            0,
            LocalEviction::default(),
        );
        assert_eq!(rec_squeezed.left, 512 * MIB);
        assert_eq!(rec_squeezed.device_local_left, 512 * MIB);
        assert_eq!(rec_squeezed.max_block_left, 512 * MIB);

        // 4. Strix Halo Windows (96 GiB BIOS carve-out + 16 GiB shared = 112 GiB):
        //    passing `unified_heap_cap = Some(heap0 + heap1)` preserves full
        //    multi-heap headroom without losing a byte.
        let sh_heaps = vec![
            crate::MemoryHeap { bytes: 36_692_557_824, device_local: false },
            crate::MemoryHeap { bytes: 73_385_115_648, device_local: true },
        ];
        let sh_cap = sh_heaps[0].bytes + sh_heaps[1].bytes;
        let sh_budgets = [
            crate::HeapBudget { budget: sh_heaps[0].bytes, usage: 0 },
            crate::HeapBudget { budget: sh_heaps[1].bytes, usage: 40 * GIB },
        ];
        let sh_held = [0u64, 40 * GIB];
        let sh_least = sh_cap.div_ceil(TARGET_MEMORY_OBJECTS);
        let sh_submit =
            seismic_topology::vulkan_non_device_local_submit_reserve(sh_heaps[1].bytes, sh_least);
        let uncapped = reconcile_heaps_headroom(
            &[1, 0],
            &sh_heaps,
            &sh_budgets,
            &sh_held,
            sh_submit,
            true,
            true,
            sh_heaps[1].bytes,
            sh_least,
            None,
            None,
            0,
            0,
            LocalEviction::default(),
        );
        let capped = reconcile_heaps_headroom(
            &[1, 0],
            &sh_heaps,
            &sh_budgets,
            &sh_held,
            sh_submit,
            true,
            true,
            sh_heaps[1].bytes,
            sh_least,
            None,
            Some(sh_cap),
            0,
            0,
            LocalEviction::default(),
        );
        assert_eq!(capped, uncapped, "Strix Halo BIOS carve-out cap must lose zero bytes");
    }
}
