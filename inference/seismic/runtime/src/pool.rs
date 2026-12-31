//! A device's granule pools (`seismic_memory::pool`) and the slab
//! stores over them: the storage the expert bank's records and the KV slabs
//! live in.
//!
//! - A load opens one pool per store a contract places in, once
//!   ([`Pool::open`]); fixtures open their own beside it. Its blocks are the backend's plain allocations
//!   (`OpenedKind::allocate_block`), each charged to the pool's ledger entry
//!   by the backend that makes it, through the device's charges
//!   ([`PoolCharges`]) as every allocation is.
//! - A slab is one granule. A store's address table holds each slot's region
//!   addresses, in the device's own memory, and each entry is written in
//!   place as one 8-byte store: by the host as a slab is added or freed
//!   where the host addresses the table, else as device work ordered after
//!   the work submitted before it, as it is when a slab moves
//!   ([`Pool::return_freed`]) and while a move's write of the table is
//!   pending; never by a host write through staging, which waits for the
//!   device's queue. So a
//!   slab is added, freed or moved beside device work that reads the table,
//!   never waiting on it: device work in flight reads the old address or
//!   the new one, each a whole slab's bytes held until that work completes.
//! - A free slot names the pool's absent granule, zero and held by no slab,
//!   so a masked load of a free slot reads device memory of a whole slab.
//! - The pool's blocks, its absent granule and its stores' tables share one
//!   hazard domain: device work bound to a store is a use of its pool, host
//!   access to a slab orders after it, and a granule a slab released is
//!   claimable once the pool's work submitted by then completes. A released
//!   granule leaves its slab once no view of it remains ([`SlabHold`]).
//! - A block is returned to the OS once every granule of it is free: no
//!   work in flight then reaches it, but its storage's release waits for
//!   every use of the domain, so a block leaves the pool at once and is
//!   released as the work in flight when it left ends, from that work's
//!   completion, never by a wait on the thread that returned it
//!   ([`Pool::return_freed`]).
//! - A block is emptied for outside demand by moving its live slabs into
//!   free granules of other blocks: each slab's copy and its store's
//!   repoint are device work ordered after the work submitted before them
//!   and before the work submitted after (`native::moves`), each moved
//!   slab's old granule released behind it, so the yield that asks for the
//!   bytes spends only their enqueue. A slab a view holds never moves: work
//!   no native queue orders (a transfer) holds the views of what it reads
//!   and writes until it completes, so no move copies bytes still landing.
//! - A store's leading slabs may be lent: records of an allocation its owner
//!   made, viewed for the store's life and never freed.

use crate::api::device::DeviceInner;
use crate::api::tensor::TensorInner;
use crate::api::TensorError;
use crate::completion::DeviceCompletion;
use crate::driver::{AccessGroup, Allocation, DeviceUses};
use crate::native::moves::{self, MoveStep};
use crate::memory::{Charges, Entry, Wiring};
use seismic_compiler::errors::ExecutionError;
use seismic_lang::ids::RepresentationId;
use seismic_memory::pool::{BlockId, Blocks, Claimed, Fence, GranuleId, GranulePool, Move};
use seismic_topology::Contract;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};

/// How a pool's blocks are sized, which its opener decides
/// ([`Pool::open`]'s `block_bytes`).
pub use seismic_memory::pool::{block_bytes, block_bytes_for_capacity, BlockSize, BlockSizing, NativeAllocations, SizingError};

/// The alignment every native allocation a block is starts at, at least:
/// what a slab's alignment divides (`seismic::SlabLayout::slab_alignment`
/// starts at it).
///
/// A layout contract the runtime imposes on every backend, not a device
/// limit it reads, so it is one constant and not a per-backend query: a
/// slab's offsets inside a granule, and so the layout the kernels are
/// compiled against, are the same on every device. Every block's address is
/// checked against it as the block is allocated ([`Blocks::allocate`]): a
/// device whose allocations are weaker fails that check, loudly, rather
/// than shaping the layout to it.
pub const BLOCK_ALIGNMENT: u64 = 256;

/// The work that read a released granule: the pool's newest uses when it
/// was released.
impl Fence for DeviceUses {
    fn completed(&self) -> bool {
        self.ended()
    }

    fn wait(&self) {
        self.retire();
    }
}

/// A block's view of its pool's entry: every charge the backend makes for
/// the block passes through it to the entry, which it counts, so the bytes
/// the block holds in its store are exactly what was charged for it,
/// whatever the backend rounded or took beside it.
struct BlockEntry {
    entry: Arc<dyn Entry>,
    charged: AtomicU64,
}

impl Entry for BlockEntry {
    fn store(&self) -> &seismic_topology::StoreIdentity {
        self.entry.store()
    }

    fn change(&self) -> crate::memory::Change {
        self.entry.change()
    }

    fn on_close(&self, closed: Box<dyn FnOnce() + Send>) {
        self.entry.on_close(closed);
    }

    fn closed(&self) -> bool {
        self.entry.closed()
    }

    fn take(&self, change: &crate::memory::Change, bytes: u64, wiring: Wiring) -> Result<(), crate::memory::Refused> {
        self.entry.take(change, bytes, wiring)?;
        self.charged.fetch_add(bytes, Ordering::AcqRel);
        Ok(())
    }

    fn took(&self, change: &crate::memory::Change, bytes: u64, wiring: Wiring) {
        self.entry.took(change, bytes, wiring);
        self.charged.fetch_add(bytes, Ordering::AcqRel);
    }

    fn freed(&self, change: &crate::memory::Change, bytes: u64, wiring: Wiring) {
        let before = self.charged.fetch_sub(bytes, Ordering::AcqRel);
        assert!(before >= bytes, "invariant violated: a block frees {bytes} of the {before} bytes charged for it");
        self.entry.freed(change, bytes, wiring);
    }
}

/// One block of a pool: its allocation, and what was charged for it.
struct PoolBlock {
    allocation: Arc<Allocation>,
    charged: Arc<BlockEntry>,
}

impl PoolBlock {
    /// The bytes it holds in its store, as charged to the pool's entry.
    fn held(&self) -> u64 {
        self.charged.charged.load(Ordering::Acquire)
    }
}

/// A pool's blocks: allocations of its store from the backend's plain
/// allocator, in the pool's hazard domain.
#[derive(Clone)]
struct PoolBlocks {
    device: Arc<DeviceInner>,
    /// The kinds of the pool's contract that lie in its store, in placement
    /// order: a block lies along the path of the one it lands in.
    kinds: Vec<u32>,
    access: Arc<AccessGroup>,
}

impl Blocks for PoolBlocks {
    type Block = PoolBlock;
    type Fence = DeviceUses;
    type Error = ExecutionError;

    fn allocate(&self, bytes: u64, entry: &Arc<dyn Entry>, fill: SlabFill) -> Result<PoolBlock, ExecutionError> {
        let charged = Arc::new(BlockEntry { entry: entry.clone(), charged: AtomicU64::new(0) });
        let through: Arc<dyn Entry> = charged.clone();
        let allocation = self.device.allocate_block(&self.kinds, bytes, &through, self.access.clone(), fill)?;
        let address = self.device.allocation_address(&allocation, 0);
        assert!(
            address % BLOCK_ALIGNMENT == 0,
            "invariant violated: a native allocation at {address:#x} is not {BLOCK_ALIGNMENT}-byte aligned"
        );
        Ok(PoolBlock { allocation, charged })
    }

    fn held(&self, block: &PoolBlock) -> u64 {
        block.held()
    }

    fn address(&self, block: &PoolBlock) -> u64 {
        self.device.allocation_address(&block.allocation, 0)
    }
}

/// Who holds a granule: a store's slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Holder {
    store: u64,
    slot: usize,
}

/// The charges a pool's memory is made through, both of one device: its
/// blocks, whose granules its slabs claim and release, through `blocks`;
/// its absent granule, which no slab holds and the pool holds for its life,
/// through `absent`. A ledger that counts what the blocks' entry holds
/// beyond its slabs' granules as granules a claim can take holds the absent
/// granule apart, so it is never counted as one.
#[derive(Clone)]
pub struct PoolCharges {
    blocks: Charges,
    absent: Charges,
}

impl PoolCharges {
    /// Every byte of the pool made through `charges`: a tally's or a
    /// fixture's, which counts what the pool holds without telling its
    /// granules apart.
    pub fn one(charges: &Charges) -> Self {
        Self { blocks: charges.clone(), absent: charges.clone() }
    }

    /// The pool's blocks made through `blocks`, its absent granule through
    /// `absent`.
    ///
    /// # Panics
    /// Where they are charges of two devices.
    pub fn apart(blocks: Charges, absent: Charges) -> Self {
        absent.of_device(blocks.device());
        Self { blocks, absent }
    }
}

/// One store's granule pool on a device. Clones name the same pool.
#[derive(Clone)]
pub struct Pool(Arc<PoolShared>);

/// A weak handle to a granule pool ([`Pool::downgrade`]), used by reclaimers
/// so the store's ledger holds no strong reference to the pool.
#[derive(Clone)]
pub struct WeakPool(Weak<PoolShared>);

impl WeakPool {
    pub fn upgrade(&self) -> Option<Pool> {
        self.0.upgrade().map(Pool)
    }
}

impl Pool {
    pub fn downgrade(&self) -> WeakPool {
        WeakPool(Arc::downgrade(&self.0))
    }
}

struct PoolShared {
    device: Arc<DeviceInner>,
    contract: Contract,
    blocks: PoolBlocks,
    entry: Arc<dyn Entry>,
    granule: u64,
    block_bytes: u64,
    /// One zero granule no slab holds, which every free slot of the pool's
    /// stores names, in the pool's hazard domain (as every block and table
    /// of the pool is).
    absent: PoolBlock,
    state: Mutex<PoolState>,
    grow_gate: seismic_memory::pool::GrowGate,
}

struct PoolState {
    granules: GranulePool<PoolBlocks, Holder>,
    /// The stores claiming from the pool, by identity: whose tables a
    /// vacate repoints.
    stores: HashMap<u64, Weak<Slots>>,
    /// Blocks out of the pool, every granule free, each with the pool's
    /// uses when it left: released as those end ([`Pool::return_empty`]).
    releasing: Vec<(PoolBlock, Arc<DeviceUses>)>,
    /// Number of [`Pool::return_empty`] calls currently dropping released
    /// blocks outside the pool lock.
    dropping: usize,
    /// Total bytes of released blocks currently dropping outside the pool lock
    /// (counted in [`Pool::held_bytes`] until their backing allocations drop).
    dropping_bytes: u64,
    /// Whether a thread waits on released granules' and releasing blocks'
    /// flights ([`Pool::await_owed`]): one at a time.
    waiting: bool,
    /// Callbacks registered via [`Pool::wake_on_release`], drained and fired
    /// outside the pool lock once `releasing` is empty, `dropping == 0`, and
    /// `waiting` is false.
    wakers: Vec<Box<dyn FnOnce() + Send>>,
    /// Unsettled [`AdoptFence`]s created by [`Slots::adopt`] whose async
    /// `MoveStep::Copy` completions should be retired once their flights end
    /// ([`Pool::return_freed_sync`] and [`Pool::await_owed`]).
    pending_adopts: Vec<Arc<AdoptFence>>,
    #[cfg(test)]
    waiters: Vec<std::thread::JoinHandle<()>>,
}

impl PoolState {
    fn is_releasing(&self) -> bool {
        !self.releasing.is_empty() || self.waiting || self.dropping > 0
    }
}

impl PoolShared {
    fn state(&self) -> MutexGuard<'_, PoolState> {
        seismic_memory::assert_blocking_allocation_allowed("PoolShared::state");
        self.state.lock().expect("granule pool lock poisoned")
    }

    /// Allocate one pool block outside all pool and slab locks.
    fn allocate_block(&self, fill: SlabFill) -> Result<PoolBlock, ExecutionError> {
        seismic_memory::assert_blocking_allocation_allowed("PoolShared::allocate_block");
        self.blocks.allocate(self.block_bytes, &self.entry, fill)
    }

    /// Perform one single-flight growth step outside all pool and slab locks.
    /// Returns `Ok(true)` if this thread allocated and installed a block, or
    /// `Ok(false)` if it waited for another thread's growth to finish.
    fn grow_once(&self, fill: SlabFill) -> Result<bool, ExecutionError> {
        match self.grow_gate.enter_or_wait() {
            seismic_memory::pool::GrowTurn::Waited => Ok(false),
            seismic_memory::pool::GrowTurn::Grow(_guard) => {
                let block = self.allocate_block(fill)?;
                self.state().granules.install(block, fill);
                Ok(true)
            }
        }
    }

    /// The newest uses of the pool's hazard domain: what a granule released
    /// now waits for.
    fn uses(&self) -> DeviceUses {
        self.absent.allocation.last_device_uses()
    }
}

impl Pool {
    /// A new pool of the store `contract` places in on `charges`' device,
    /// of `granule`-byte granules in `block_bytes`-byte blocks
    /// (`seismic_memory::pool::block_bytes`), made through `charges` (its
    /// blocks through one, its absent granule, allocated now, through the
    /// other), each charged to their entry of that store, in the kind they
    /// are confined to where they are, holding no block until it grows. Its
    /// owner decides who shares it, by its clones: a load opens each of its
    /// stores' pools once and hands it to every store that claims from it,
    /// while each load, tuning or qualification fixture on the device holds
    /// pools of its own, at its own granule, beside them. Refused for a
    /// block of no whole granules, or charges confined to a kind of none of
    /// the store's.
    ///
    /// # Panics
    /// Through charges that allocate nothing in that store
    /// ([`Charges::none`]): a pool's granules are bytes.
    pub fn open(charges: &PoolCharges, contract: Contract, granule: u64, block_bytes: u64) -> Result<Self, TensorError> {
        let refused = |why: String| TensorError::SlabLayout(why);
        let device = charges.blocks.device();
        let topology = device.topology();
        let store = topology
            .first_store(device.info(), contract)
            .ok_or_else(|| refused(format!("{contract:?} places in no store of the device")))?;
        let made = charges.blocks.of(contract, granule)?;
        let absent = charges.absent.of(contract, granule)?;
        assert_eq!(made.kinds, absent.kinds, "invariant violated: a pool's absent granule made in other kinds than its blocks");
        let (entry, absent) = (made.entry.clone(), absent.entry.clone());
        if granule == 0
            || granule % BLOCK_ALIGNMENT != 0
            || block_bytes < granule
            || block_bytes % granule != 0
            || block_bytes / granule > u64::from(u32::MAX)
        {
            return Err(refused(format!(
                "a pool block of {block_bytes} bytes is no whole number of {granule}-byte granules, \
                 each a multiple of {BLOCK_ALIGNMENT} bytes"
            )));
        }
        let kinds = device
            .info()
            .placement(contract)
            .iter()
            .map(|&id| topology.kind(id).expect("a placement names kinds of its revision"))
            .filter(|kind| {
                kind.paths()
                    .first()
                    .and_then(|&path| topology.access_path(path))
                    .is_some_and(|path| path.store() == store)
            })
            .map(|kind| kind.native().id)
            .filter(|kind| made.kinds.contains(kind))
            .collect::<Vec<_>>();
        if kinds.is_empty() {
            return Err(refused(format!("a pool of {contract:?} made through charges confined to none of its store's kinds {:?}", made.kinds)));
        }
        let access = Arc::new(AccessGroup::default());
        let blocks = PoolBlocks { device: device.clone(), kinds, access: access.clone() };
        let absent = blocks.allocate(granule, &absent, SlabFill::Zeroed)?;
        let shared = Arc::new(PoolShared {
            device: device.clone(),
            contract,
            blocks: blocks.clone(),
            entry: entry.clone(),
            granule,
            block_bytes,
            absent,
            state: Mutex::new(PoolState {
                granules: GranulePool::new(blocks, granule, block_bytes),
                stores: HashMap::new(),
                releasing: Vec::new(),
                dropping: 0,
                dropping_bytes: 0,
                waiting: false,
                wakers: Vec::new(),
                pending_adopts: Vec::new(),
                #[cfg(test)]
                waiters: Vec::new(),
            }),
            grow_gate: seismic_memory::pool::GrowGate::new(),
        });
        Ok(Self(shared))
    }

    /// How `device`'s backend makes its native allocations, as discovery
    /// reports them (`seismic_topology::Limits::allocations`): what a
    /// pool's blocks are sized by (`seismic_memory::pool::block_bytes`).
    pub fn native_allocations(device: &Arc<DeviceInner>) -> NativeAllocations {
        device.info.limits().allocations()
    }

    pub fn granule(&self) -> u64 {
        self.0.granule
    }

    pub fn block_bytes(&self) -> u64 {
        self.0.block_bytes
    }

    /// The bytes the pool holds in its store: its blocks, those out of it
    /// not yet released among them, and its absent granule, as charged to
    /// its entries.
    pub fn held_bytes(&self) -> u64 {
        let state = self.0.state();
        state.granules.held_bytes()
            + state.releasing.iter().map(|(block, _)| block.held()).sum::<u64>()
            + state.dropping_bytes
            + self.0.absent.held()
    }

    /// Granules claimable now, in process.
    pub fn free_granules(&self) -> usize {
        self.0.state().granules.free_granules()
    }

    /// Bytes freed for outside demand not yet returned to the OS or driver.
    pub fn owed(&self) -> u64 {
        self.0.state().granules.owed()
    }

    /// Whether the pool has blocks awaiting flight completion before dropping
    /// to the OS/driver, blocks currently dropping outside the pool lock, or
    /// an `await_owed` waiter in flight.
    pub fn releasing(&self) -> bool {
        self.0.state().is_releasing()
    }

    /// Register a one-shot callback to fire once every block currently
    /// releasing, dropping, or awaited by [`Self::await_owed`] has dropped to
    /// the OS/driver. Fires immediately outside the pool lock if nothing is
    /// releasing, dropping, or awaited.
    pub fn wake_on_release(&self, wake: impl FnOnce() + Send + 'static) {
        let immediate = {
            let mut state = self.0.state();
            if !state.is_releasing() {
                Some(wake)
            } else {
                state.wakers.push(Box::new(wake));
                None
            }
        };
        if let Some(wake) = immediate {
            wake();
        }
    }

    /// Drain and fire registered release wakers outside the pool lock when no
    /// blocks remain in `releasing`, none are dropping off-lock, and no
    /// `await_owed` waiter is running.
    fn fire_release_wakers(&self) {
        let wakers = {
            let mut state = self.0.state();
            if !state.is_releasing() {
                std::mem::take(&mut state.wakers)
            } else {
                Vec::new()
            }
        };
        for wake in wakers {
            wake();
        }
    }

    /// Block until `releasing` is empty, `dropping == 0`, and `waiting` is false.
    pub(crate) fn wait_release_idle(&self) {
        let done = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let signal = done.clone();
        self.wake_on_release(move || {
            let (lock, cond) = &*signal;
            *lock.lock().expect("release wait lock poisoned") = true;
            cond.notify_all();
        });
        let (lock, cond) = &*done;
        let mut finished = lock.lock().expect("release wait lock poisoned");
        while !*finished {
            finished = cond.wait(finished).expect("release wait lock poisoned");
        }
    }

    /// Allocate one block, admitted by the pool's entry first: the pool's
    /// grow step, allocated outside the pool's lock. Refused
    /// (`ExecutionError::AllocationCapacity` where the entry refuses), nothing
    /// changes.
    pub fn grow(&self) -> Result<(), TensorError> {
        while !self.0.grow_once(SlabFill::Zeroed).map_err(TensorError::Execution)? {}
        Ok(())
    }

    /// Take every block whose granules are all free out of the pool: the
    /// bytes they hold, returned to the OS or driver. No work in flight
    /// reaches such a block, but its storage's release waits for every use
    /// of the pool's hazard domain, which it shares: a block that left with
    /// none in flight is released now, the others once the work in flight
    /// when they left ends, from its completion ([`Self::await_owed`]). So
    /// this never waits for device work; claims and releases of other
    /// granules go on meanwhile.
    fn return_empty(&self, async_drop: bool) -> u64 {
        // The uses before the blocks leave: work submitted after reaches
        // no granule of theirs, every one free.
        let uses = Arc::new(self.0.uses());
        let (bytes, released, released_bytes) = {
            let mut state = self.0.state();
            let returned = state.granules.return_empty();
            let bytes: u64 = returned.iter().map(|(_, held)| held).sum();
            state.releasing.extend(returned.into_iter().map(|(block, _)| (block, uses.clone())));
            let (released, releasing): (Vec<_>, Vec<_>) =
                std::mem::take(&mut state.releasing).into_iter().partition(|(_, uses)| uses.ended());
            state.releasing = releasing;
            let released_bytes: u64 = released.iter().map(|(block, _)| block.held()).sum();
            if !released.is_empty() {
                state.dropping += 1;
                state.dropping_bytes += released_bytes;
            }
            (bytes, released, released_bytes)
        };
        if !released.is_empty() {
            // Released outside the pool's lock, behind work that has ended.
            // Keep `dropping > 0` and `dropping_bytes` charged until `released`
            // has physically dropped so `releasing()`, `held_bytes()`, and
            // `wake_on_release()` never observe idle early.
            struct DropGuard {
                pool: Pool,
                bytes: u64,
            }
            impl Drop for DropGuard {
                fn drop(&mut self) {
                    let wakers = {
                        let mut state = self.pool.0.state();
                        state.dropping -= 1;
                        state.dropping_bytes -= self.bytes;
                        if !state.is_releasing() {
                            std::mem::take(&mut state.wakers)
                        } else {
                            Vec::new()
                        }
                    };
                    for wake in wakers {
                        wake();
                    }
                }
            }
            let guard = DropGuard { pool: self.clone(), bytes: released_bytes };
            if async_drop {
                let handle = seismic_memory::pool::after(Vec::<Arc<DeviceUses>>::new(), move || {
                    let _guard = guard;
                    drop(released);
                });
                #[cfg(test)]
                self.0.state().waiters.push(handle);
                #[cfg(not(test))]
                drop(handle);
            } else {
                let _guard = guard;
                drop(released);
            }
        } else {
            self.fire_release_wakers();
        }
        bytes
    }

    /// Return every block whose granules are currently all free to the OS or
    /// driver without vacating partially-occupied blocks (infallible: submits
    /// no GPU work). Blocks with no in-flight uses drop synchronously on this
    /// thread so freshly rolled-back empty blocks immediately release their
    /// ledger charge and device memory before the caller retries; any empty
    /// block still behind an active flight is queued for `await_owed()`.
    pub fn return_empty_blocks(&self) -> u64 {
        let returned = self.return_empty(false);
        self.await_owed();
        returned
    }

    fn return_freed_inner(&self, freed: u64, spawn_waiter: bool) -> Result<(u64, bool), TensorError> {
        self.0.state().granules.owe(freed);
        let mut returned = self.return_empty(spawn_waiter);
        let mut skip = std::collections::BTreeSet::new();
        let mut deferred = false;
        loop {
            let owed = self.0.state().granules.owed() > 0;
            if !owed {
                break;
            }
            match self.vacate_emptiest(&mut skip) {
                Ok(VacateStep::Vacated(bytes)) => returned += bytes,
                Ok(VacateStep::Skipped) => continue,
                Ok(VacateStep::Deferred) => {
                    deferred = true;
                    break;
                }
                Ok(VacateStep::None) => break,
                Err(TensorError::Execution(
                    error @ (ExecutionError::DeviceRefused { .. }
                    | ExecutionError::AllocationCapacity { .. }
                    | ExecutionError::AllocationFailed(_)),
                )) => {
                    // Under memory pressure, keep any empty blocks already
                    // returned and leave remaining owed bytes queued for later
                    // drain rather than poisoning shrink/reclaim as broken.
                    tracing::warn!(
                        returned,
                        owed = self.0.state().granules.owed(),
                        "pool block vacation deferred after device capacity refusal: {error}"
                    );
                    break;
                }
                Err(error) => return Err(error),
            }
        }
        // What emptied meanwhile: a vacated block whose copies completed as
        // they were submitted, its bytes counted already, and any other.
        returned += self.return_empty(spawn_waiter);
        if spawn_waiter {
            self.await_owed();
        }
        Ok((returned, deferred))
    }

    /// Return `freed` bytes to the OS or driver, what a shrink of the
    /// pool's holders freed for outside demand, with whatever the pool
    /// still owes: every empty block first ([`Self::return_empty`]), then,
    /// while what is owed exceeds the granules still awaiting the flight
    /// that read them, the emptiest block emptied ([`Self::vacate_emptiest`])
    /// until nothing is owed past them or the emptiest block cannot be
    /// emptied, then whatever emptied meanwhile. A granule awaiting its flight is no shortfall: it returns as
    /// that flight ends, from its completion ([`Self::await_owed`]), so no
    /// copy, and no wait for the flight, is spent on it. Only this call
    /// vacates: the yield that asks for the bytes is the one that enqueues
    /// the copies. It never waits for device work (but on Metal, whose
    /// copies the host makes once the pool's work has ended,
    /// `native::moves`).
    ///
    /// The bytes returned: of the blocks out of the pool, each released to
    /// the OS now or as the work in flight when it left ends, and of the
    /// blocks emptied, each released as its slabs' copies complete. No later
    /// call returns them again; the pool's entries are charged for each until
    /// it is released, so its ledger shows the return then.
    /// Whether [`Self::return_freed`] with `freed == 0` can return an empty
    /// block or vacate a serving block right now without waiting for future
    /// granule releases.
    pub fn can_return_freed(&self) -> bool {
        self.0.state().granules.can_return_freed()
    }

    pub fn return_freed(&self, freed: u64) -> Result<u64, TensorError> {
        self.return_freed_inner(freed, true).map(|(returned, _)| returned)
    }

    /// Synchronously return `freed` bytes to the OS or driver, waiting on any
    /// in-flight fences that pin freed granules or vacated blocks so every
    /// returned block is physically dropped and its ledger entry freed before
    /// this call returns.
    pub fn return_freed_sync(&self, freed: u64) -> Result<u64, TensorError> {
        let (mut returned, mut deferred) = match self.return_freed_inner(freed, false) {
            Ok(outcome) => outcome,
            Err(error) => {
                self.await_owed();
                return Err(error);
            }
        };
        loop {
            let fences = {
                let mut state = self.0.state();
                let mut fences = state.granules.awaited().unwrap_or_default();
                fences.extend(state.releasing.iter().map(|(_, uses)| uses.clone()));
                fences
            };
            if fences.is_empty() {
                if deferred && self.0.state().granules.owed() > 0 {
                    if let Err(error) = self.0.device.wait_host_gates_open() {
                        self.await_owed();
                        return Err(TensorError::Execution(error));
                    }
                    let (more_returned, more_deferred) = match self.return_freed_inner(0, false) {
                        Ok(outcome) => outcome,
                        Err(error) => {
                            self.await_owed();
                            return Err(error);
                        }
                    };
                    returned += more_returned;
                    deferred = more_deferred;
                    continue;
                }
                break;
            }
            for fence in &fences {
                fence.wait();
            }
            returned += self.return_empty(false);
            let more = self.0.state().granules.owed() > 0;
            if more {
                let (more_returned, more_deferred) = match self.return_freed_inner(0, false) {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        self.await_owed();
                        return Err(error);
                    }
                };
                returned += more_returned;
                deferred = more_deferred;
            } else {
                deferred = false;
            }
        }
        self.wait_release_idle();
        self.settle_pending_adopts();
        Ok(returned)
    }

    /// Wait on and settle any [`AdoptFence`]s queued by [`Slots::adopt`] on
    /// this non-blocking-free thread, flipping `AdoptFence::settled` to `true`
    /// and dropping their `DeviceCompletion`s so subsequent host reads inside
    /// `NoBlockingAllocationGuard` take the lock-free fast path.
    fn settle_pending_adopts(&self) {
        let adopts = std::mem::take(&mut self.0.state().pending_adopts);
        for fence in adopts {
            let _ = fence.wait();
        }
    }

    /// Where blocks wait on flights to return, return them as those flights
    /// end: a thread of its own blocks on them
    /// ([`seismic_memory::pool::after`]), woken by their completion, and
    /// returns what emptied and what may be released ([`Self::return_empty`]),
    /// then waits again on what is still in flight. It waits on the
    /// granules released behind a flight where the pool owes the OS bytes,
    /// on those of a block emptied for it whatever is owed, and on the work
    /// a block out of the pool waits for. It never vacates: a copy out runs
    /// only inside the yield that asked for the bytes
    /// ([`Self::return_freed`]), never in the background mid-decode, so a
    /// debt that emptied blocks do not pay waits for the next yield. One
    /// such thread at a time; with nothing in flight to wait on, none runs.
    fn await_owed(&self) {
        let fences = {
            let mut state = self.0.state();
            if state.waiting {
                return;
            }
            let mut fences = state.granules.awaited().unwrap_or_default();
            fences.extend(state.releasing.iter().map(|(_, uses)| uses.clone()));
            if fences.is_empty() && state.pending_adopts.is_empty() {
                return;
            }
            state.waiting = true;
            fences
        };
        self.spawn_await_owed(fences);
    }

    fn spawn_await_owed(&self, fences: Vec<Arc<DeviceUses>>) {
        let pool = self.clone();
        let handle = seismic_memory::pool::after(fences, move || {
            // Keep `waiting = true` across `return_empty()` and the re-check
            // so `wake_on_release()` / `releasing()` never observe a gap before
            // newly emptied blocks have physically dropped.
            pool.return_empty(false);
            pool.settle_pending_adopts();
            let next = {
                let mut state = pool.0.state();
                let mut fences = state.granules.awaited().unwrap_or_default();
                fences.extend(state.releasing.iter().map(|(_, uses)| uses.clone()));
                if fences.is_empty() && state.pending_adopts.is_empty() {
                    state.waiting = false;
                    let wakers = if !state.is_releasing() {
                        std::mem::take(&mut state.wakers)
                    } else {
                        Vec::new()
                    };
                    Err(wakers)
                } else {
                    Ok(fences)
                }
            };
            match next {
                Ok(fences) => pool.spawn_await_owed(fences),
                Err(wakers) => {
                    for wake in wakers {
                        wake();
                    }
                }
            }
        });
        #[cfg(test)]
        self.0.state().waiters.push(handle);
        #[cfg(not(test))]
        drop(handle);
    }

    #[cfg(test)]
    fn join_waiters(&self) {
        loop {
            let waiters = std::mem::take(&mut self.0.state().waiters);
            if waiters.is_empty() {
                break;
            }
            for handle in waiters {
                handle.join().unwrap();
            }
        }
    }

    /// Empty the block with the fewest live granules for outside demand:
    /// each live slab is moved into a free granule of another block, its
    /// copy and its store's repoint device work ordered after the work
    /// submitted before and before the work submitted after
    /// ([`Slots::adopt`], `native::moves`), one submission a store, and its
    /// old granule released behind them. The block is then returning
    /// (`GranulePool::vacated`): it returns as those copies complete
    /// ([`Self::await_owed`]), and its bytes, returned, pay what is owed now.
    /// None where no block can be emptied (too few granules free
    /// elsewhere), or the emptiest did not empty: where a slab stays (a view
    /// holds it, or its store's moves were refused) the block serves again,
    /// the slabs moved out staying at their new granules, the rest where
    /// they were; a refusal's error returns then.
    fn vacate_emptiest(&self, skip: &mut std::collections::BTreeSet<BlockId>) -> Result<VacateStep, TensorError> {
        let pool = &self.0;
        let vacating = {
            let mut state = pool.state();
            let Some(block) = state.granules.emptiest_excluding(skip) else {
                return Ok(VacateStep::None);
            };
            let Some(vacating) = state.granules.vacate(block) else {
                return Ok(VacateStep::None);
            };
            vacating
        };
        let block: BlockId = vacating.block();
        let mut by_store = std::collections::BTreeMap::<u64, Vec<Move<Holder>>>::new();
        for moved in vacating.moves() {
            by_store.entry(moved.holder.store).or_default().push(*moved);
        }
        let (mut failure, mut stays, mut deferred) = (None, false, false);
        for (store, moved) in by_store {
            if deferred {
                let mut state = pool.state();
                for m in &moved {
                    state.granules.release(m.to, None);
                }
                continue;
            }
            let slots = pool.state().stores.get(&store).and_then(Weak::upgrade);
            let adopted = match &slots {
                Some(slots) => slots.adopt(&moved),
                None => Ok(AdoptOutcome::Done(vec![Adopted::Left; moved.len()])),
            };
            match adopted {
                Ok(AdoptOutcome::Done(adopted)) => {
                    for (moved, adopted) in moved.iter().zip(adopted) {
                        match adopted {
                            Adopted::Moved => {}
                            // Its new granule goes back free.
                            Adopted::Left => pool.state().granules.release(moved.to, None),
                            Adopted::Viewed => {
                                pool.state().granules.release(moved.to, None);
                                stays = true;
                            }
                        }
                    }
                }
                Ok(AdoptOutcome::Deferred) => {
                    let mut state = pool.state();
                    for m in &moved {
                        state.granules.release(m.to, None);
                    }
                    deferred = true;
                    stays = true;
                }
                // The store's moves failed: release any destination granule not
                // already handed to a `GranuleHold` (which releases on drop).
                Err((error, owned)) => {
                    let mut state = pool.state();
                    for (moved, is_owned) in moved.iter().zip(owned) {
                        if !is_owned {
                            state.granules.release(moved.to, None);
                        }
                    }
                    failure = Some(error);
                    stays = true;
                }
            }
        }
        if stays {
            // A slab stayed in the block: it serves again, the slabs moved
            // out staying at their new granules. Skip this block in this
            // return pass so another block can still vacate (unless compaction
            // was deferred behind a parked host gate, in which case stop
            // vacating until the gate opens).
            pool.state().granules.unvacate(vacating);
            if deferred {
                return match failure {
                    Some(error) => Err(error),
                    None => Ok(VacateStep::Deferred),
                };
            }
            skip.insert(block);
            match failure {
                Some(error) => Err(error),
                None => Ok(VacateStep::Skipped),
            }
        } else {
            debug_assert!(failure.is_none());
            // A concurrent `region_view` during `Slots::adopt`'s unlocked
            // submission phase (or a detached view on a freed slot) may still
            // hold a source granule's `SlabHold`, keeping that granule
            // `Granule::Held` until the view drops.
            let mut state = pool.state();
            match state.granules.try_vacated(vacating) {
                Ok(bytes) => Ok(VacateStep::Vacated(bytes)),
                Err(vacating) => {
                    state.granules.unvacate(vacating);
                    skip.insert(block);
                    Ok(VacateStep::Skipped)
                }
            }
        }
    }
}

/// Outcome of one [`Pool::vacate_emptiest`] attempt.
enum VacateStep {
    /// A block was vacated and marked returning; its held bytes.
    Vacated(u64),
    /// The emptiest block had a viewed slab and was skipped; try another.
    Skipped,
    /// A host-gated submission is currently parked on the compute queue, so
    /// compaction defers without enqueueing an `AdoptFence` behind that gate.
    Deferred,
    /// No block can be vacated now.
    None,
}

/// A granule claimed for a slab, held while its slab or any view of it
/// lives ([`SlabHold`]): as the last drops it leaves the slab, free to claim
/// once the pool's work submitted by then completes. So a freed slab's bytes
/// outlive every view that could still reach them.
struct GranuleHold {
    pool: Arc<PoolShared>,
    granule: GranuleId,
}

/// Lifecycle of an adopted slab's asynchronous copy and table repoint
/// ([`Slots::adopt`]).
enum AdoptState {
    /// Phase 4 (`MoveStep::Word` table repoint) is still submitting.
    Pending,
    /// Table repoint submitted; `copy_done` is the `MoveStep::Copy` completion
    /// that must end before unordered queues or the host access the new granule.
    Submitted(Option<Arc<dyn DeviceCompletion>>),
    /// The copy has ended (or completed synchronously on submission).
    Settled,
    /// Phase 4 failed or aborted and the slot was rolled back to its source granule.
    Failed(String),
}

/// Deferred adoption completion attached to an adopted slab's [`SlabHold`].
///
/// [`Slots::region_view`] never queries, waits on, or destroys device
/// completions — it only clones `Arc<SlabHold>` under the `Slots::slabs` leaf
/// lock so callers holding `residency` or `NoBlockingAllocationGuard` (which
/// answer parked GPU kernels) can never block on the CUDA/Vulkan driver.
/// Consumers that access the slab outside the compute queue's hazard-domain
/// ordering (async transfer queues and direct host reads/writes) call
/// [`SlabHold::wait_adopted`] on their own non-blocking-free threads.
struct AdoptFence {
    settled: AtomicBool,
    state: Mutex<AdoptState>,
    changed: Condvar,
}

impl AdoptFence {
    fn pending() -> Self {
        Self {
            settled: AtomicBool::new(false),
            state: Mutex::new(AdoptState::Pending),
            changed: Condvar::new(),
        }
    }

    fn submitted(&self, copy_done: Option<Arc<dyn DeviceCompletion>>) {
        {
            let mut state = self.state.lock().expect("adopt fence lock poisoned");
            if copy_done.is_none() {
                *state = AdoptState::Settled;
                self.settled.store(true, Ordering::Release);
            } else {
                *state = AdoptState::Submitted(copy_done);
            }
        }
        self.changed.notify_all();
    }

    fn failed(&self, reason: String) {
        let stale = {
            let mut state = self.state.lock().expect("adopt fence lock poisoned");
            std::mem::replace(&mut *state, AdoptState::Failed(reason))
        };
        self.changed.notify_all();
        drop(stale);
    }

    fn is_settled(&self) -> bool {
        self.settled.load(Ordering::Acquire)
    }

    fn wait(&self) -> Result<(), ExecutionError> {
        if self.is_settled() {
            return Ok(());
        }
        seismic_memory::assert_blocking_allocation_allowed("AdoptFence::wait");
        let done = {
            let mut state = self.state.lock().expect("adopt fence lock poisoned");
            loop {
                match &*state {
                    AdoptState::Pending => {
                        state = self.changed.wait(state).expect("adopt fence lock poisoned");
                    }
                    AdoptState::Settled => return Ok(()),
                    AdoptState::Failed(reason) => {
                        return Err(ExecutionError::SubmissionFailed(reason.clone()));
                    }
                    AdoptState::Submitted(done) => break done.clone(),
                }
            }
        };
        if let Some(done) = done {
            done.ended()?;
        }
        let stale = {
            let mut state = self.state.lock().expect("adopt fence lock poisoned");
            if matches!(&*state, AdoptState::Submitted(_)) {
                self.settled.store(true, Ordering::Release);
                Some(std::mem::replace(&mut *state, AdoptState::Settled))
            } else {
                None
            }
        };
        drop(stale);
        Ok(())
    }
}

/// Test-only handle to an unsettled [`AdoptFence`] attached to a slab slot
/// ([`SlabStore::attach_pending_adopt_for_test`]).
#[cfg(feature = "fixtures")]
pub struct PendingAdoptGate(Arc<AdoptFence>);

#[cfg(feature = "fixtures")]
impl PendingAdoptGate {
    /// Settle the simulated adoption so `Tensor::is_adopted()` becomes `true`
    /// and any blocked `Tensor::wait_adopted()` returns `Ok(())`.
    pub fn settle(self) {
        self.0.submitted(None);
    }
}

static NEXT_SLAB_HOLD_ID: AtomicU64 = AtomicU64::new(1);

/// A slab's place, held by the slab and by every view of its regions
/// (`TensorInner::in_slab`): its store's slot, and its granule where it is
/// a pool's. A view's bytes are that slot's slab's, which no other store
/// holds, so binding's no-alias check finds the slot a view lies in without
/// a search (`api::tensor::Reaching`).
pub(crate) struct SlabHold {
    /// Monotonic lease identity unique to this slab hold (never reused even if
    /// the granule is later reassigned inside the same live `PoolBlock`).
    id: u64,
    /// The store's identity ([`Slots::id`]).
    store: u64,
    slot: usize,
    granule: Option<GranuleHold>,
    /// Present on slabs moved by [`Slots::adopt`]: defers waiting for the
    /// compute queue's `Copy(from -> to)` out of [`Slots::region_view`] and
    /// onto unordered consumers (`TransferInner::copy`, host reads/writes).
    adopt: Option<Arc<AdoptFence>>,
}

impl SlabHold {
    fn new(
        store: u64,
        slot: usize,
        granule: Option<GranuleHold>,
        adopt: Option<Arc<AdoptFence>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            id: NEXT_SLAB_HOLD_ID.fetch_add(1, Ordering::Relaxed),
            store,
            slot,
            granule,
            adopt,
        })
    }

    /// Monotonic identity of this slab lease.
    pub(crate) fn identity(&self) -> u64 {
        self.id
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(store: u64, slot: usize) -> Arc<Self> {
        Self::new(store, slot, None, None)
    }

    /// The identity of the store whose slot holds the slab.
    pub(crate) fn store(&self) -> u64 {
        self.store
    }

    /// The slot that holds the slab, as long as it is not freed.
    pub(crate) fn slot(&self) -> usize {
        self.slot
    }

    /// Wait for any pending slab-adoption copy (`Slots::adopt`) populating
    /// this slab to finish before unordered queues or direct host access
    /// touch its bytes. Lock-free no-op once settled or for non-adopted slabs.
    pub(crate) fn wait_adopted(&self) -> Result<(), ExecutionError> {
        match &self.adopt {
            Some(fence) => fence.wait(),
            None => Ok(()),
        }
    }

    /// Whether any pending slab-adoption copy (`Slots::adopt`) populating
    /// this slab has settled. Lock-free and driver-free; safe inside a
    /// no-blocking-allocation scope.
    pub(crate) fn is_adopted(&self) -> bool {
        self.adopt.as_ref().is_none_or(|fence| fence.is_settled())
    }
}

impl Drop for GranuleHold {
    /// Released behind the pool's newest uses; where the pool owes the OS
    /// bytes, they return as those uses end ([`Pool::await_owed`]).
    fn drop(&mut self) {
        let uses = Arc::new(self.pool.uses());
        self.pool.state().granules.release(self.granule, Some(uses));
        Pool(self.pool.clone()).await_owed();
    }
}

pub use seismic_memory::SlabFill;

/// How a store's slabs are laid out.
#[derive(Clone, Debug)]
pub struct SlabGeometry {
    pub rows_per_slab: u64,
    pub logical_rows: u64,
    pub capacity: usize,
    /// The bytes of one slab, its regions laid out within it.
    pub slab_bytes: u64,
    /// The least multiple of every region's alignment.
    pub slab_alignment: u64,
    /// Each region: its representation, the shape of one of its rows, and
    /// its byte offset in a slab.
    pub regions: Vec<(RepresentationId, Vec<u64>, u64)>,
}

/// One slot's slab.
struct Slab {
    /// Each region's allocation and byte offset in it.
    regions: Vec<(Arc<Allocation>, u64)>,
    /// Its place in the store, and its granule where it is a pool's: not
    /// for a lent slab, nor a copy's ([`Slots::copy`]).
    hold: Arc<SlabHold>,
    /// Monotonic count of [`Slots::region_view`] calls on this slab, so
    /// [`Slots::adopt`] detects any view created (and possibly written and
    /// dropped) during its unlocked copy phase.
    views: u64,
}

impl Slab {
    fn new(regions: Vec<(Arc<Allocation>, u64)>, hold: Arc<SlabHold>) -> Self {
        Self { regions, hold, views: 0 }
    }

    fn granule(&self) -> Option<GranuleId> {
        self.hold.granule.as_ref().map(|hold| hold.granule)
    }
}

/// The store's backed slabs keyed by slot index: O(backed) memory and
/// O(backed) ordered iteration instead of allocating or scanning all
/// `capacity` slots.
#[derive(Default)]
struct Slabs {
    slots: BTreeMap<usize, Slab>,
}

impl Slabs {
    fn from_map(slots: BTreeMap<usize, Slab>) -> Self {
        Self { slots }
    }

    fn insert(&mut self, slot: usize, slab: Slab) {
        self.slots.insert(slot, slab);
    }

    fn take(&mut self, slot: usize) -> Option<Slab> {
        self.slots.remove(&slot)
    }
}

/// What a slot did with a granule moved out of a vacating block
/// ([`Slots::adopt`]).
#[derive(Clone, Copy)]
enum Adopted {
    /// Its copy and repoint enqueued: the old granule is released behind
    /// them.
    Moved,
    /// The slot holds another granule now, or none: the old one left it.
    Left,
    /// A view of the slab holds the old granule, which stays where it is.
    Viewed,
}

/// Device-wide registry of slab stores whose [`SlabStore::free_slabs`] deferred
/// repointing freed slots' device address-table entries to `pool.absent` after
/// a device execution/capacity error.
///
/// Fast path: one `AtomicBool` load (`false` whenever no free encountered a
/// device error — zero lock overhead). Whenever `true`, device compute
/// submission paths call [`Self::flush`] before acquiring submission permits or
/// encoding GPU work so no kernel can ever execute while a freed slot's table
/// entry still holds a stale granule address.
#[derive(Default)]
pub(crate) struct PendingSlabRepairs {
    has_pending: AtomicBool,
    stores: Mutex<Vec<Weak<Slots>>>,
}

impl PendingSlabRepairs {
    pub(crate) fn register(&self, slots: Weak<Slots>) {
        let mut list = self.stores.lock().expect("pending slab repairs lock poisoned");
        list.retain(|existing| existing.strong_count() > 0);
        if !list.iter().any(|existing| Weak::ptr_eq(existing, &slots)) {
            list.push(slots);
        }
        self.has_pending.store(true, Ordering::Release);
    }

    pub(crate) fn flush(&self) -> Result<(), ExecutionError> {
        if !self.has_pending.load(Ordering::Acquire) {
            return Ok(());
        }
        // Snapshot live stores without clearing `has_pending` yet so concurrent
        // submitters also serialize through `Slots::flush_pending_absent()`
        // (`slots.mutate()`) and never submit ahead of the absent repoint.
        let snapshot: Vec<Weak<Slots>> = {
            let mut list = self.stores.lock().expect("pending slab repairs lock poisoned");
            list.retain(|weak| weak.strong_count() > 0);
            if list.is_empty() {
                self.has_pending.store(false, Ordering::Release);
                return Ok(());
            }
            list.clone()
        };
        for weak in &snapshot {
            if let Some(slots) = weak.upgrade() {
                slots.flush_pending_absent()?;
            }
        }
        let mut list = self.stores.lock().expect("pending slab repairs lock poisoned");
        list.retain(|weak| weak.upgrade().is_some_and(|slots| slots.has_pending_absent()));
        if list.is_empty() {
            self.has_pending.store(false, Ordering::Release);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn has_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }
}

/// Outcome of [`Slots::adopt`] for one store's moves out of a vacating block.
enum AdoptOutcome {
    /// Per-move outcome (`Moved`, `Left`, or `Viewed`).
    Done(Vec<Adopted>),
    /// A host-gated submission is parked/active on the compute queue, so no
    /// copies were submitted and no slabs were relocated.
    Deferred,
}

/// A store's slots and its address table, shared by the store, the views of
/// its regions and its pool.
pub(crate) struct Slots {
    id: u64,
    device: Arc<DeviceInner>,
    /// The pool its slabs are granules of; none for a copy.
    pool: Option<Arc<PoolShared>>,
    /// A record table of `regions × capacity` entries, region-major
    /// ([`Self::entry`]): entry `(region, slot)` the device address of that
    /// region of that slot's slab, or of the absent slab. Kernels bind a
    /// region's entries as `[capacity, 2]` u32 ([`Self::region_bytes`]).
    table: Arc<Allocation>,
    capacity: usize,
    slab_bytes: u64,
    /// Each region's byte offset in a granule.
    offsets: Vec<u64>,
    /// Per region, a globally unique synthetic allocation identity
    /// (`fresh_allocation_identity`), disjoint from every physical
    /// `Allocation::identity()` and from every other `(Slots, region)`.
    region_ids: Vec<u64>,
    /// The device address every free slot names: a whole slab's bytes.
    absent: u64,
    /// The leading slots whose slabs are lent, never freed.
    lent: usize,
    /// Per region, where its lent slabs lie: the allocation they are lent
    /// from, each in its own hazard domain, and the byte offset of slot 0's
    /// region in it, slot `s`'s `s` of the region's slab bytes after; empty
    /// for a store that lends none.
    lent_regions: Vec<(Arc<Allocation>, u64)>,
    /// The table's generation: bumped inside `self.slabs()` after every
    /// mutation (`add_slabs`, `free_slab`, `adopt`) so `SlabView::reach()`
    /// never caches stale slabs under a new generation.
    generation: AtomicU64,
    /// Serializes mutations (`add_slabs`, `free_slab`, `adopt`) so `slabs`
    /// stays a leaf lock for `region_view` / `backed` / `backed_count` / `reach`
    /// and is never held across `pool.state()`, `granules.grow()`,
    /// `repointed()`, `moves::submit()`, or `point_many()`.
    mutate: Mutex<()>,
    slabs: Mutex<Slabs>,
    /// Lock-free mirror of `slabs.slots` membership and length, updated under
    /// `slabs` on every insertion and removal so `is_backed` and `backed_count`
    /// never acquire the `slabs` mutex.
    backed: Box<[AtomicBool]>,
    backed_count: AtomicUsize,
    /// The device work that last wrote the table ([`Self::adopt`] or
    /// [`Self::point_many`]), while it may still run: a later repoint is
    /// ordered after it, never a host write it could land over. Changed under
    /// the mutate lock.
    repointed: Mutex<Option<Arc<dyn DeviceCompletion>>>,
    /// Monotonic counter incremented whenever a table repoint was submitted to
    /// the device compute queue (`moves::submit`) rather than written
    /// synchronously on the host: lets live growth callers observe whether
    /// `add_slabs` deferred table visibility behind already-submitted GPU work
    /// without touching driver queries.
    device_repoints: AtomicU64,
    /// Fast-path mirror of `!pending_absent.is_empty()`.
    has_pending_absent: AtomicBool,
    /// Unbacked slots freed while `point_many` hit a device error (e.g. Vulkan
    /// `DeviceRefused` under memory pressure). Piggybacked onto the next
    /// `point_many` / `add_slabs` / `adopt`, or flushed before any compute
    /// submission or table inspection via [`PendingSlabRepairs::flush`].
    pending_absent: Mutex<BTreeSet<usize>>,
    /// Test-only fault injection hook forcing `point_many` / `moves::submit`
    /// repoints on this store to fail with the stored `ExecutionError`.
    #[cfg(test)]
    inject_point_error: Mutex<Option<ExecutionError>>,
}

/// Whether a [`Slots::point_many`] call writes only newly claimed, previously
/// unbacked slots (`Fresh`) or overwrites entries that in-flight device work
/// may still read (`Live`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PointKind {
    /// Every slot in `updates` was previously unbacked (`self.absent`), so no
    /// in-flight device work reads its prior address as live data.
    Fresh,
    /// One or more slots were live (`free_slabs`, `permute_slots`,
    /// `flush_pending_absent`): never overwritten via an unordered host store
    /// while device work may use the pool's hazard domain.
    Live,
}

impl Slots {
    fn mutate(&self) -> MutexGuard<'_, ()> {
        seismic_memory::assert_blocking_allocation_allowed("Slots::mutate");
        self.mutate.lock().expect("slab store mutate lock poisoned")
    }

    fn slabs(&self) -> MutexGuard<'_, Slabs> {
        self.slabs.lock().expect("slab store lock poisoned")
    }

    pub(crate) fn device(&self) -> &Arc<DeviceInner> {
        &self.device
    }

    /// The store's identity, which its slabs' holds name
    /// ([`SlabHold::store`]).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The unique logical allocation identity for region `region` of this store.
    pub(crate) fn region_identity(&self, region: usize) -> u64 {
        self.region_ids[region]
    }

    /// The leading slots whose slabs are lent: `0..lent`.
    pub(crate) fn lent(&self) -> usize {
        self.lent
    }

    /// Where region `region`'s lent slabs lie: the allocation they are lent
    /// from and slot 0's byte offset in it, each next slot's a slab of the
    /// region after; none where the store lends none.
    pub(crate) fn lent_region(&self, region: usize) -> Option<(&Arc<Allocation>, u64)> {
        self.lent_regions.get(region).map(|(lender, offset)| (lender, *offset))
    }

    pub(crate) fn table(&self) -> &Arc<Allocation> {
        &self.table
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// A table of `regions × capacity` entries in `access`, of `contract`
    /// through `charges`: record-table storage, aligned to its entry, as every
    /// reader of an entry (a native kernel's, [`Self::point_many`]'s atomic
    /// store) reads it whole.
    fn allocate_table(
        charges: &Charges,
        contract: Contract,
        regions: usize,
        capacity: usize,
        access: Option<Arc<AccessGroup>>,
    ) -> Result<Arc<Allocation>, TensorError> {
        let bytes = (regions as u64)
            .checked_mul(capacity as u64)
            .and_then(seismic_lang::registry::record_table_bytes)
            .ok_or_else(|| TensorError::SlabLayout("a slab table's bytes overflow".into()))?;
        Ok(charges.allocate_contract(contract, bytes, seismic_lang::registry::RECORD_TABLE_ENTRY_BYTES, access)?)
    }

    /// Where entry `(region, slot)` lies in the table, in bytes.
    pub(crate) fn entry(&self, region: usize, slot: usize) -> u64 {
        seismic_lang::registry::record_table_entry((region * self.capacity + slot) as u64)
    }

    /// The bytes of one region's entries.
    pub(crate) fn region_bytes(&self) -> u64 {
        self.entry(1, 0)
    }

    /// Where region `region`'s entries start in the table, in bytes.
    pub(crate) fn region_offset(&self, region: usize) -> u64 {
        self.entry(region, 0)
    }

    /// The allocations device work bound to a view of the store reaches
    /// besides the table's hazard domain, which every pooled slab shares:
    /// the lenders', each once.
    pub(crate) fn lenders(&self) -> impl Iterator<Item = &Arc<Allocation>> {
        let lent = &self.lent_regions;
        lent.iter()
            .enumerate()
            .filter(move |(region, (lender, _))| !lent[..*region].iter().any(|(earlier, _)| Arc::ptr_eq(earlier, lender)))
            .map(|(_, (lender, _))| lender)
    }

    /// The table's generation now: a view's reach read after it shows
    /// every slab change before it ([`Self::point`]).
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Point each `(slot, base_address)` pair's entries, region by region, at
    /// `base_address + self.offsets[region]`: one 8-byte store each, which
    /// device work in flight reads whole, old or new, and which never waits for
    /// device work. A host store where the host addresses the table and no
    /// device write of it may still run ([`Self::adopt`]), which the host store
    /// could land before; else one batched submission of ordered words
    /// (`native::moves`), after the work submitted before and before the work
    /// submitted after. Never a host write through staging (`Storage::write` of
    /// storage the host does not address): on a backend whose staging copy is a
    /// submission to the device's one queue (Vulkan), the host would wait
    /// behind every flight in flight, and behind a flight parked on a gate, for
    /// the gate, which the writing thread may be the one to answer.
    pub(crate) fn has_pending_absent(&self) -> bool {
        self.has_pending_absent.load(Ordering::Acquire)
    }

    fn pending_absent_excluding(&self, exclude: impl Fn(usize) -> bool) -> Vec<usize> {
        if !self.has_pending_absent() {
            return Vec::new();
        }
        let pending = self.pending_absent.lock().expect("slab pending absent lock poisoned");
        pending
            .iter()
            .copied()
            .filter(|&slot| !exclude(slot) && !self.is_backed(slot))
            .collect()
    }

    fn clear_pending_absent(&self, cleared: impl IntoIterator<Item = usize>) {
        if !self.has_pending_absent() {
            return;
        }
        let mut pending = self.pending_absent.lock().expect("slab pending absent lock poisoned");
        for slot in cleared {
            pending.remove(&slot);
        }
        // Also prune any slot that is currently backed (defensive).
        pending.retain(|&slot| !self.is_backed(slot));
        self.has_pending_absent.store(!pending.is_empty(), Ordering::Release);
    }

    fn defer_absent_repoints(self: &Arc<Self>, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        {
            let mut pending = self.pending_absent.lock().expect("slab pending absent lock poisoned");
            pending.extend(slots.iter().copied());
            self.has_pending_absent.store(true, Ordering::Release);
        }
        self.device.pending_slab_repairs.register(Arc::downgrade(self));
    }

    pub(crate) fn flush_pending_absent(&self) -> Result<(), ExecutionError> {
        if !self.has_pending_absent() {
            return Ok(());
        }
        let _mutate = self.mutate();
        if !self.has_pending_absent() {
            return Ok(());
        }
        self.point_many(&[], PointKind::Live)
    }

    fn point_many(&self, updates: &[(usize, u64)], kind: PointKind) -> Result<(), ExecutionError> {
        #[cfg(test)]
        if let Some(error) = self.inject_point_error.lock().expect("inject lock").clone() {
            return Err(error);
        }
        let dirty = self.pending_absent_excluding(|slot| updates.iter().any(|&(u, _)| u == slot));
        if updates.is_empty() && dirty.is_empty() {
            self.clear_pending_absent(std::iter::empty());
            return Ok(());
        }
        let mut repointed = self.repointed();
        let pending = repointed.as_ref().is_some_and(|written| matches!(written.completed(), Ok(false)));
        // Overwriting a previously live table entry (`PointKind::Live`, or any
        // piggybacked `pending_absent` repair) via an unordered host store
        // would race in-flight GPU work still reading that entry (#991). Only
        // use the host-store fast path when either:
        // - every slot is newly claimed from `self.absent` (`PointKind::Fresh`)
        //   with no piggybacked `dirty` slots, or
        // - `self.table.try_acquire(true)` proves zero device work is in flight
        //   or currently encoding on the pool's `AccessGroup` and holds an
        //   exclusive host write permit across the stores + fence.
        // Otherwise route through queue-ordered `moves::submit` so the repoint
        // executes strictly after all already-submitted device work.
        let must_order = kind == PointKind::Live || !dirty.is_empty();
        let host_write = self.table.storage().host_address().filter(|_| !pending).and_then(|base| {
            if !must_order {
                Some((base, None))
            } else {
                self.table.try_acquire(true).map(|permit| (base, Some(permit)))
            }
        });
        match host_write {
            Some((base, _permit)) => {
                let write_slot = |slot: usize, base_address: u64| {
                    for (region, &region_offset) in self.offsets.iter().enumerate() {
                        let offset = self.entry(region, slot);
                        // SAFETY: an 8-byte-aligned entry inside the table,
                        // which lives as `self` does; device work only reads it
                        // and `_permit` excludes device work when `must_order`.
                        unsafe {
                            AtomicU64::from_ptr(base.as_ptr().add(offset as usize).cast())
                                .store(base_address + region_offset, Ordering::Release);
                        }
                    }
                };
                for &(slot, base_address) in updates {
                    write_slot(slot, base_address);
                }
                for &slot in &dirty {
                    write_slot(slot, self.absent);
                }
                // Drain per-core x86 write-combining buffers when `self.table`
                // lies in uncached `Contract::Upload` memory before returning
                // to callers that submit device work from another thread.
                std::sync::atomic::fence(Ordering::SeqCst);
            }
            None => {
                let mut words = Vec::with_capacity((updates.len() + dirty.len()) * self.offsets.len());
                for &(slot, base_address) in updates {
                    for (region, &region_offset) in self.offsets.iter().enumerate() {
                        words.push(MoveStep::Word {
                            destination: &self.table,
                            offset: self.entry(region, slot),
                            value: base_address + region_offset,
                        });
                    }
                }
                for &slot in &dirty {
                    for (region, &region_offset) in self.offsets.iter().enumerate() {
                        words.push(MoveStep::Word {
                            destination: &self.table,
                            offset: self.entry(region, slot),
                            value: self.absent + region_offset,
                        });
                    }
                }
                let completion = moves::submit(&self.device, &self.table, &words)?;
                if completion.is_some() {
                    self.device_repoints.fetch_add(1, Ordering::Release);
                }
                *repointed = completion;
            }
        }
        self.clear_pending_absent(updates.iter().map(|&(slot, _)| slot).chain(dirty));
        Ok(())
    }

    fn repointed(&self) -> MutexGuard<'_, Option<Arc<dyn DeviceCompletion>>> {
        self.repointed.lock().expect("slab table repoint lock poisoned")
    }

    /// Whether `slot` is currently backed by a slab, without acquiring locks,
    /// creating a view, or touching any driver state.
    pub(crate) fn is_backed(&self, slot: usize) -> bool {
        self.backed
            .get(slot)
            .is_some_and(|backed| backed.load(Ordering::Acquire))
    }

    /// A view of region `region` of slot `slot`'s slab as `representation`
    /// over `extents` (its rows), holding the slab's granule; none for a
    /// free slot.
    ///
    /// Strictly non-blocking and free of driver calls: acquires only the
    /// `Slots::slabs` leaf lock, so callers holding `residency` or a
    /// `NoBlockingAllocationGuard` (which answer parked GPU kernels) can
    /// never wait on the device or contend with driver context locks. Any
    /// pending adoption copy from [`Self::adopt`] is carried on the returned
    /// tensor's [`SlabHold`] and awaited by unordered consumers
    /// (`TransferInner::copy`, direct host reads/writes) outside those scopes.
    pub(crate) fn region_view(
        &self,
        slot: usize,
        region: usize,
        representation: RepresentationId,
        extents: &[u64],
    ) -> Result<Option<TensorInner>, TensorError> {
        let (allocation, offset, hold) = {
            let mut slabs = self.slabs();
            let Some(slab) = slabs.slots.get_mut(&slot) else {
                return Ok(None);
            };
            slab.views = slab.views.wrapping_add(1);
            let (allocation, offset) = slab.regions[region].clone();
            let hold = slab.hold.clone();
            (allocation, offset, hold)
        };
        TensorInner::in_slab(&self.device, allocation, offset, representation, extents, Some(hold)).map(Some)
    }

    /// The views of region `region` of `count` slots from `first`, as
    /// [`Self::region_view`].
    pub(crate) fn region_views(
        &self,
        region: usize,
        first: usize,
        count: usize,
        representation: RepresentationId,
        extents: &[u64],
    ) -> Result<Vec<Option<Arc<TensorInner>>>, TensorError> {
        (first..first + count)
            .map(|slot| Ok(self.region_view(slot, region, representation, extents)?.map(Arc::new)))
            .collect()
    }

    /// Where region `region` of each backed slot in `first..first + count` lies
    /// now as `(slot - first, (Allocation::identity, byte offset, bytes))`,
    /// sorted by relative slot index: what device work bound to a view of those
    /// slots reaches, in O(backed) time and space without keeping a removed
    /// slab's pool block alive inside a cached reach.
    pub(crate) fn reach(
        &self,
        region: usize,
        first: usize,
        count: usize,
        bytes: u64,
    ) -> Vec<(usize, (u64, u64, u64))> {
        self.slabs()
            .slots
            .range(first..first + count)
            .map(|(&slot, slab)| {
                let (allocation, offset) = &slab.regions[region];
                (slot - first, (allocation.identity(), *offset, bytes))
            })
            .collect()
    }

    /// Take each of `moved`, this store's moves out of a vacating block,
    /// where its slot's slab is still the granule it moves from and nothing
    /// but the slab holds it: copy the slab into its new granule and repoint
    /// the slot's entries, as device work ordered after the work submitted
    /// before and before the work submitted after (`native::moves`), so this
    /// never waits for device work (but on Metal); each old granule is then
    /// released behind it, and work in flight keeps reading and writing the
    /// old granules it names, whose bytes the copy follows. A view of a slab
    /// would read and write the old granule after the copy, so a viewed slab
    /// stays where it is.
    ///
    /// On error, returns `(error, owned)` where `owned[i]` is true when
    /// `moved[i].to` was already transferred to a [`GranuleHold`] (which
    /// releases it on drop) and must not be released again by the caller.
    fn adopt(&self, moved: &[Move<Holder>]) -> Result<AdoptOutcome, (TensorError, Vec<bool>)> {
        let pool = self.pool.as_ref().expect("a store whose granules move is a pool's");
        let _mutate = self.mutate();
        // Phase 1: classify candidate moves under a brief `slabs` leaf lock
        // and snapshot each candidate's `views` counter, then drop `slabs`
        // before touching `pool.state()`, `repointed()`, or `moves::submit()`
        // so concurrent `region_view` calls (for example `expert-requests`
        // answering a parked GPU kernel) never block behind device submission.
        let (mut adopted, recorded_views): (Vec<Adopted>, Vec<u64>) = {
            let slabs = self.slabs();
            moved
                .iter()
                .map(|moved| match slabs.slots.get(&moved.holder.slot) {
                    Some(slab) if slab.granule() == Some(moved.from) => {
                        match Arc::strong_count(&slab.hold) > 1 {
                            true => (Adopted::Viewed, 0),
                            false => (Adopted::Moved, slab.views),
                        }
                    }
                    Some(_) | None => (Adopted::Left, 0),
                })
                .unzip()
        };
        let moving: Vec<usize> = adopted
            .iter()
            .enumerate()
            .filter_map(|(i, status)| matches!(status, Adopted::Moved).then_some(i))
            .collect();
        if moving.is_empty() {
            return Ok(AdoptOutcome::Done(adopted));
        }
        let blocks: Vec<(Arc<Allocation>, Arc<Allocation>)> = {
            let state = pool.state();
            moving
                .iter()
                .map(|&i| {
                    let m = &moved[i];
                    (state.granules.block(m.from.block).allocation.clone(), state.granules.block(m.to.block).allocation.clone())
                })
                .collect()
        };
        // Phase 2 (no `slabs` lock held): submit ONLY `MoveStep::Copy`
        // (`from -> to`), leaving `self.table` and `self.slabs` pointing to
        // `from`. Any concurrent `region_view` during Phase 2 succeeds
        // immediately on `from` (no parked-kernel deadlock) and increments
        // `slab.views`, which Phase 3 detects so no write to `from` can ever
        // be orphaned behind a repointed table entry.
        //
        // Uses `try_prepare` + `try_submit_prepared` so compaction NEVER
        // enqueues `MoveStep::Copy` behind a parked host-gated submission on
        // Vulkan or blocks while holding `native.order` on CUDA; if a host
        // gate is parked/active, defer cleanly before touching `self.slabs`.
        let move_permit = match moves::try_prepare(&self.device, &self.table) {
            Ok(Some(permit)) => permit,
            Ok(None) => return Ok(AdoptOutcome::Deferred),
            Err(error) => return Err((error.into(), vec![false; moved.len()])),
        };
        let at = |granule: GranuleId| u64::from(granule.index) * pool.granule;
        let copies: Vec<MoveStep<'_>> = moving
            .iter()
            .zip(&blocks)
            .map(|(&i, (from, to))| MoveStep::Copy {
                source: from,
                source_offset: at(moved[i].from),
                destination: to,
                destination_offset: at(moved[i].to),
                bytes: self.slab_bytes,
            })
            .collect();
        let copy_written = {
            #[cfg(test)]
            if let Some(error) = self.inject_point_error.lock().expect("inject lock").clone() {
                return Err((error.into(), vec![false; moved.len()]));
            }
            let _repointed = self.repointed();
            match moves::try_submit_prepared(&self.device, &self.table, &copies, &move_permit) {
                Ok(moves::MoveOutcome::Submitted(written)) => written,
                Ok(moves::MoveOutcome::Deferred) => return Ok(AdoptOutcome::Deferred),
                Err(error) => return Err((error.into(), vec![false; moved.len()])),
            }
        };
        // Phase 3 (brief `slabs` leaf lock): confirm which slots were NOT
        // viewed during Phase 2 and immediately install their destination
        // slabs carrying a pending `AdoptFence`. Any concurrent `region_view`
        // during Phase 4 returns the destination view immediately without
        // blocking or querying the driver, and any unordered consumer awaits
        // `AdoptFence` outside `residency` / `NoBlockingAllocationGuard`
        // before accessing `to`.
        let mut owned = vec![false; moved.len()];
        let mut confirmed: Vec<usize> = Vec::with_capacity(moving.len());
        let mut previous: Vec<(usize, Slab)> = Vec::with_capacity(moving.len());
        let mut fence: Option<Arc<AdoptFence>> = None;
        {
            let mut slabs = self.slabs();
            for (&i, (_, to)) in moving.iter().zip(blocks) {
                let m = &moved[i];
                let untouched = matches!(
                    slabs.slots.get(&m.holder.slot),
                    Some(slab)
                        if slab.granule() == Some(m.from)
                            && slab.views == recorded_views[i]
                            && Arc::strong_count(&slab.hold) == 1
                );
                if untouched {
                    let adopt_fence = fence.get_or_insert_with(|| Arc::new(AdoptFence::pending())).clone();
                    let new_slab = Slab::new(
                        self.offsets.iter().map(|offset| (to.clone(), at(m.to) + offset)).collect(),
                        SlabHold::new(
                            self.id,
                            m.holder.slot,
                            Some(GranuleHold { pool: pool.clone(), granule: m.to }),
                            Some(adopt_fence),
                        ),
                    );
                    let old_slab = std::mem::replace(
                        slabs.slots.get_mut(&m.holder.slot).expect("checked above"),
                        new_slab,
                    );
                    previous.push((m.holder.slot, old_slab));
                    owned[i] = true;
                    confirmed.push(i);
                } else {
                    adopted[i] = Adopted::Viewed;
                }
            }
            if !confirmed.is_empty() {
                self.generation.fetch_add(1, Ordering::AcqRel);
            }
        }
        let Some(fence) = fence else {
            return Ok(AdoptOutcome::Done(adopted));
        };
        // Restore `previous`, bump `generation`, fail `fence`, and drop the
        // rolled-back destination slabs outside `self.slabs()` if Phase 4
        // fails or unwinds.
        struct AdoptRollbackGuard<'a> {
            slots: &'a Slots,
            fence: Arc<AdoptFence>,
            previous: Vec<(usize, Slab)>,
        }
        impl AdoptRollbackGuard<'_> {
            fn disarm(mut self) -> Vec<(usize, Slab)> {
                std::mem::take(&mut self.previous)
            }

            fn rollback(mut self, reason: String) {
                self.restore(reason);
            }

            fn restore(&mut self, reason: String) {
                let previous = std::mem::take(&mut self.previous);
                if previous.is_empty() {
                    return;
                }
                let rolled_back = {
                    let mut slabs = self.slots.slabs();
                    let rolled_back: Vec<Option<Slab>> = previous
                        .into_iter()
                        .map(|(slot, old)| slabs.slots.insert(slot, old))
                        .collect();
                    self.slots.generation.fetch_add(1, Ordering::AcqRel);
                    rolled_back
                };
                self.fence.failed(reason);
                drop(rolled_back);
            }
        }
        impl Drop for AdoptRollbackGuard<'_> {
            fn drop(&mut self) {
                self.restore("slab adoption aborted".into());
            }
        }
        let guard = AdoptRollbackGuard { slots: self, fence: fence.clone(), previous };
        // Phase 4 (no `slabs` lock held): repoint `self.table` for confirmed
        // slots only, ordered after `copy_written` on the same queue, and
        // piggyback any deferred absent-slab repoints.
        let dirty = self.pending_absent_excluding(|slot| confirmed.iter().any(|&i| moved[i].holder.slot == slot));
        let mut words: Vec<MoveStep<'_>> = confirmed
            .iter()
            .flat_map(|&i| {
                let m = &moved[i];
                self.offsets.iter().enumerate().map(move |(region, offset)| MoveStep::Word {
                    destination: &self.table,
                    offset: self.entry(region, m.holder.slot),
                    value: m.to_address + offset,
                })
            })
            .collect();
        for &slot in &dirty {
            for (region, &offset) in self.offsets.iter().enumerate() {
                words.push(MoveStep::Word {
                    destination: &self.table,
                    offset: self.entry(region, slot),
                    value: self.absent + offset,
                });
            }
        }
        let submitted = {
            let mut repointed = self.repointed();
            match moves::submit_words_prepared(&self.device, &self.table, &words, &move_permit) {
                Ok(written) => {
                    *repointed = written.or_else(|| copy_written.clone());
                    Ok(())
                }
                Err(error) => Err(error),
            }
        };
        drop(move_permit);
        if let Err(error) = submitted {
            guard.rollback(error.to_string());
            return Err((error.into(), owned));
        }
        self.clear_pending_absent(confirmed.iter().map(|&i| moved[i].holder.slot).chain(dirty));
        // Phase 5 (outside `slabs` and `repointed`): disarm rollback, publish
        // `copy_written` on the `AdoptFence` so unordered consumers await the
        // copy, and drop old `SlabHold`s so each old granule releases behind
        // the pool's newest uses (the copy and repoint among them).
        let previous = guard.disarm();
        fence.submitted(copy_written);
        if !fence.is_settled() {
            pool.state().pending_adopts.push(fence);
        }
        drop(previous);
        Ok(AdoptOutcome::Done(adopted))
    }

    /// A store of fixed slabs, one region of `representation` over
    /// `extents` (a slab's rows) each, holding `images` (`None` a free
    /// slot), in storage of their own: a slab view's copy
    /// (`TensorInner::copy_of`). Its free slots name its first slab.
    pub(crate) fn copy(
        charges: &Charges,
        representation: RepresentationId,
        extents: &[u64],
        images: &[Option<Vec<u8>>],
    ) -> Result<Arc<Self>, TensorError> {
        let device = charges.device();
        let id = crate::driver::fresh_allocation_identity();
        let capacity = images.len();
        let table = Self::allocate_table(charges, Contract::DeviceOnly, 1, capacity, None)?;
        let slabs = images
            .iter()
            .enumerate()
            .map(|(slot, image)| {
                image
                    .as_ref()
                    .map(|bytes| {
                        let slab = TensorInner::from_host_in(charges, representation, extents, bytes, Some(table.access_group().clone()))?;
                        Ok::<_, TensorError>(Slab::new(
                            vec![(slab.allocation().clone(), 0)],
                            SlabHold::new(id, slot, None, None),
                        ))
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let address = |slab: &Slab| device.allocation_address(&slab.regions[0].0, 0);
        let absent = slabs.iter().flatten().next().map_or(0, address);
        let words = seismic_lang::registry::record_table(slabs.iter().map(|slab| slab.as_ref().map_or(absent, address)));
        // Fresh: nothing uses it yet.
        table.storage().write(0, &words)?;
        let backed: Box<[AtomicBool]> = slabs
            .iter()
            .map(|slab| AtomicBool::new(slab.is_some()))
            .collect();
        let backed_count = AtomicUsize::new(slabs.iter().filter(|slab| slab.is_some()).count());
        Ok(Arc::new(Self {
            id,
            device: device.clone(),
            pool: None,
            table,
            capacity,
            slab_bytes: crate::layout::canonical(representation, extents)?.byte_len,
            offsets: vec![0],
            region_ids: vec![crate::driver::fresh_allocation_identity()],
            absent,
            lent: 0,
            lent_regions: Vec::new(),
            generation: AtomicU64::new(0),
            mutate: Mutex::new(()),
            slabs: Mutex::new(Slabs::from_map(
                slabs
                    .into_iter()
                    .enumerate()
                    .filter_map(|(slot, slab)| slab.map(|slab| (slot, slab)))
                    .collect(),
            )),
            backed,
            backed_count,
            repointed: Mutex::new(None),
            device_repoints: AtomicU64::new(0),
            has_pending_absent: AtomicBool::new(false),
            pending_absent: Mutex::new(BTreeSet::new()),
            #[cfg(test)]
            inject_point_error: Mutex::new(None),
        }))
    }
}

impl Drop for Slots {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            pool.state().stores.remove(&self.id);
        }
        // Each slab's granule leaves once no view of it remains.
    }
}

/// A slab store over a pool: each slab one of its granules, claimed in
/// process, its region addresses in the store's table.
pub struct SlabStore {
    slots: Arc<Slots>,
    geometry: SlabGeometry,
    /// Each region's logical tensor's alias identity.
    aliases: Vec<u64>,
}

impl SlabStore {
    /// A store of `geometry` over `pool`, its leading slabs lent: `lent`
    /// holds one tensor per region (none for a store with no lent slabs),
    /// each a contiguous canonical view on the pool's device of a whole
    /// number of the region's slab rows, all as many slabs, which the store
    /// views for its life and never frees. Every other slot is free. Refused
    /// where a slab is larger than a granule and some slot is not lent, its
    /// alignment is not one every granule has, a region does not lie in the
    /// slab apart from every other, or the lent tensors do not match the
    /// regions or lie in a slab's bytes. Its address table is allocated
    /// through `charges`.
    ///
    /// # Panics
    /// Where `charges` are of another device than the pool's.
    pub fn in_pool(charges: &Charges, pool: &Pool, geometry: SlabGeometry, lent: &[Arc<TensorInner>]) -> Result<Self, TensorError> {
        let shared = &pool.0;
        let refused = |why: String| TensorError::SlabLayout(why);
        if geometry.rows_per_slab == 0 {
            return Err(refused("a slab holds at least one row".into()));
        }
        if geometry.slab_alignment == 0 || BLOCK_ALIGNMENT % geometry.slab_alignment != 0 {
            return Err(refused(format!(
                "a slab aligned to {} bytes lies in no granule, each aligned to {BLOCK_ALIGNMENT}",
                geometry.slab_alignment
            )));
        }
        // Each region's bytes of a slab, which lie in it apart from every
        // other's: binding's no-alias check takes two regions of one slab
        // as sharing none (`api::tensor::Reaching`).
        let spans = geometry
            .regions
            .iter()
            .map(|(representation, row_shape, offset)| -> Result<std::ops::Range<u64>, TensorError> {
                let slab_extents = std::iter::once(geometry.rows_per_slab).chain(row_shape.iter().copied()).collect::<Vec<_>>();
                let bytes = crate::layout::canonical(*representation, &slab_extents)?.byte_len;
                offset
                    .checked_add(bytes)
                    .filter(|&end| end <= geometry.slab_bytes)
                    .map(|end| *offset..end)
                    .ok_or_else(|| refused(format!("a slab region of {bytes} bytes at {offset} exceeds its {}-byte slab", geometry.slab_bytes)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if spans.iter().enumerate().any(|(index, span)| spans[..index].iter().any(|earlier| crate::api::tensor::meet(earlier, span))) {
            return Err(refused("two regions of a slab share bytes".into()));
        }
        let device = &shared.device;
        charges.of_device(device);
        let id = crate::driver::fresh_allocation_identity();
        let capacity = geometry.capacity;
        let mut slabs = BTreeMap::new();
        let lent_slabs = match lent {
            [] => 0,
            lent if lent.len() != geometry.regions.len() => {
                return Err(refused("a store's lent slabs take one tensor per region".into()))
            }
            lent => {
                let mut count = None;
                for (tensor, (representation, row_shape, _)) in lent.iter().zip(&geometry.regions) {
                    let slab_extents = std::iter::once(geometry.rows_per_slab).chain(row_shape.iter().copied()).collect::<Vec<_>>();
                    let slab = crate::layout::canonical(*representation, &slab_extents)?;
                    let rows = tensor.extents().first().copied().unwrap_or(0);
                    let whole = rows % geometry.rows_per_slab == 0
                        && tensor.representation() == *representation
                        && tensor.extents()[1..] == row_shape[..]
                        && Arc::ptr_eq(tensor.device(), device)
                        && !tensor.is_slab_view()
                        && crate::layout::canonical(*representation, tensor.extents())?.strides == tensor.strides()
                        && tensor.byte_len() == rows / geometry.rows_per_slab * slab.byte_len
                        // A slab's bytes are its store's alone: a view of
                        // one is never lent to another.
                        && tensor.slab_hold().is_none();
                    let slabs_of = rows / geometry.rows_per_slab;
                    if !whole || count.is_some_and(|count| count != slabs_of) {
                        return Err(refused(
                            "a lent tensor is a contiguous canonical view of whole slab rows of its region, \
                             as many slabs as every other's, on the pool's device, of no slab's bytes"
                                .into(),
                        ));
                    }
                    count = Some(slabs_of);
                }
                // A store that lends lends at least one slab, so its lent
                // regions are exactly the bytes it reaches through them.
                let count = usize::try_from(count.unwrap_or(0)).ok().filter(|&count| (1..=capacity).contains(&count)).ok_or_else(|| {
                    refused(format!("a store lends from one slab up to its {capacity} slots"))
                })?;
                for slot in 0..count {
                    let regions = lent
                        .iter()
                        .zip(&geometry.regions)
                        .map(|(tensor, (representation, row_shape, _))| {
                            let slab_extents = std::iter::once(geometry.rows_per_slab).chain(row_shape.iter().copied()).collect::<Vec<_>>();
                            let bytes = crate::layout::canonical(*representation, &slab_extents)?.byte_len;
                            Ok::<_, TensorError>((tensor.allocation().clone(), tensor.byte_offset() + slot as u64 * bytes))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    slabs.insert(slot, Slab::new(regions, SlabHold::new(id, slot, None, None)));
                }
                count
            }
        };
        // A slot not lent is free, naming the pool's absent granule, and is
        // backed by one of its granules: its slab is one.
        if lent_slabs < capacity && geometry.slab_bytes > shared.granule {
            return Err(refused(format!(
                "a slab of {} bytes exceeds the pool's {}-byte granule",
                geometry.slab_bytes, shared.granule
            )));
        }
        let table_contract = if shared.absent.allocation.storage().host_address().is_some()
            && charges.entry(shared.contract).is_some()
            && charges.of(shared.contract, 0).is_ok()
        {
            shared.contract
        } else {
            Contract::DeviceOnly
        };
        let table = Slots::allocate_table(
            charges,
            table_contract,
            geometry.regions.len(),
            capacity,
            Some(shared.absent.allocation.access_group().clone()),
        )?;
        let offsets = geometry.regions.iter().map(|(_, _, offset)| *offset).collect::<Vec<_>>();
        let absent = device.allocation_address(&shared.absent.allocation, 0);
        let slots = Arc::new(Slots {
            id,
            device: device.clone(),
            pool: Some(shared.clone()),
            table,
            capacity,
            slab_bytes: geometry.slab_bytes,
            region_ids: (0..offsets.len())
                .map(|_| crate::driver::fresh_allocation_identity())
                .collect(),
            offsets,
            absent,
            lent: lent_slabs,
            lent_regions: lent.iter().map(|tensor| (tensor.allocation().clone(), tensor.byte_offset())).collect(),
            generation: AtomicU64::new(0),
            mutate: Mutex::new(()),
            slabs: Mutex::new(Slabs::default()),
            backed: (0..capacity)
                .map(|slot| AtomicBool::new(slot < lent_slabs))
                .collect(),
            backed_count: AtomicUsize::new(lent_slabs),
            repointed: Mutex::new(None),
            device_repoints: AtomicU64::new(0),
            has_pending_absent: AtomicBool::new(false),
            pending_absent: Mutex::new(BTreeSet::new()),
            #[cfg(test)]
            inject_point_error: Mutex::new(None),
        });
        let words = seismic_lang::registry::record_table((0..slots.offsets.len()).flat_map(|region| {
            let slots = &slots;
            let slabs = &slabs;
            (0..capacity).map(move |slot| match slabs.get(&slot) {
                Some(slab) => {
                    let (allocation, offset) = &slab.regions[region];
                    slots.device.allocation_address(allocation, *offset)
                }
                None => slots.absent + slots.offsets[region],
            })
        }));
        // Fresh: nothing uses it yet.
        slots.table.storage().write(0, &words)?;
        *slots.slabs() = Slabs::from_map(slabs);
        shared.state().stores.insert(slots.id, Arc::downgrade(&slots));
        let aliases = (0..geometry.regions.len()).map(|_| crate::driver::fresh_allocation_identity()).collect();
        Ok(Self { slots, geometry, aliases })
    }

    pub fn geometry(&self) -> &SlabGeometry {
        &self.geometry
    }

    /// The slots whose slabs are lent.
    pub fn lent(&self) -> usize {
        self.slots.lent
    }

    /// The backed slots, in order.
    pub fn backed(&self) -> Vec<usize> {
        self.slots.slabs().slots.keys().copied().collect()
    }

    /// The number of backed slots, without allocating or locking.
    pub fn backed_count(&self) -> usize {
        self.slots.backed_count.load(Ordering::Acquire)
    }

    /// Whether `slot` is backed by a slab, without creating a view or
    /// bumping `Slab::views`.
    pub fn is_backed(&self, slot: usize) -> bool {
        self.slots.is_backed(slot)
    }

    /// Count of device-ordered table repoints (`moves::submit`) submitted for
    /// this store so far. Callers that grow slabs concurrently with in-flight
    /// GPU work compare this before and after [`Self::add_slabs`] to know
    /// whether the new table entries are queued behind already-submitted device
    /// work rather than immediately visible.
    pub fn device_repoints(&self) -> u64 {
        self.slots.device_repoints.load(Ordering::Acquire)
    }

    /// Region `region`'s table: `[capacity, 2]` u32, one 64-bit address an
    /// entry, what a record port binds the region's records through.
    pub fn table(&self, region: usize) -> Result<TensorInner, TensorError> {
        if region >= self.slots.offsets.len() {
            return Err(TensorError::SlabLayout("unknown slab region".into()));
        }
        self.slots.flush_pending_absent()?;
        let u32 = seismic_lang::registry::dense(seismic_lang::types::DType::U32);
        let capacity = self.slots.capacity as u64;
        let layout = crate::layout::canonical(u32, &[capacity, 2])?;
        assert_eq!(layout.byte_len, self.slots.region_bytes(), "invariant violated: a region's table view is its entries");
        Ok(TensorInner::new_view(
            self.slots.device.clone(),
            self.slots.table.clone(),
            self.slots.region_offset(region),
            layout.byte_len,
            u32,
            vec![capacity, 2],
            layout.strides,
        ))
    }

    /// The rows of region `region` of slot `slot`'s slab, holding its
    /// granule; none for a free slot.
    pub fn slab_region(&self, slot: usize, region: usize) -> Result<Option<TensorInner>, TensorError> {
        let (representation, row_shape, _) = self
            .geometry
            .regions
            .get(region)
            .ok_or_else(|| TensorError::SlabLayout("unknown slab region".into()))?;
        let extents = std::iter::once(self.geometry.rows_per_slab).chain(row_shape.iter().copied()).collect::<Vec<_>>();
        self.slots.region_view(slot, region, *representation, &extents)
    }

    /// Attach an unsettled [`AdoptFence`] to backed `slot` so downstream tests
    /// can deterministically exercise the window between `Slots::adopt` and
    /// copy settlement on any backend.
    #[cfg(feature = "fixtures")]
    pub fn attach_pending_adopt_for_test(&self, slot: usize) -> PendingAdoptGate {
        let fence = Arc::new(AdoptFence::pending());
        let mut guard = self.slots.slabs();
        let slab = guard.slots.get_mut(&slot).expect("backed slot for pending adopt test");
        Arc::get_mut(&mut slab.hold)
            .expect("unique slab hold when attaching pending adopt")
            .adopt = Some(fence.clone());
        PendingAdoptGate(fence)
    }

    /// The logical tensor of region `region`: its rows over every slot,
    /// bound through the region's table, which stays valid as slabs are
    /// added and freed.
    pub fn logical_region(&self, region: usize) -> Result<TensorInner, TensorError> {
        let (representation, row_shape, _) = self
            .geometry
            .regions
            .get(region)
            .ok_or_else(|| TensorError::SlabLayout("unknown slab region".into()))?;
        TensorInner::slabbed(
            &self.slots,
            region,
            *representation,
            self.geometry.rows_per_slab,
            self.geometry.logical_rows,
            row_shape,
            self.aliases[region],
        )
    }

    /// Back the lowest free slot with a granule of the pool, in process
    /// where one is free and otherwise by growing the pool, admitted by its
    /// entry (refused with its capacity error only where the entry refuses
    /// the block), its bytes as `fill` says. Never waits on device work.
    pub fn add_slab(&self, fill: SlabFill) -> Result<usize, TensorError> {
        self.add_slabs(1, fill).map(|slots| slots[0])
    }

    /// Like [`Self::add_slab`], skipping slots below `start_slot` (so leading
    /// read-only zero slots such as a recurrent store's zero-seed bank may
    /// remain unbacked and read the pool's zeroed absent granule).
    pub fn add_slab_from(&self, start_slot: usize, fill: SlabFill) -> Result<usize, TensorError> {
        self.add_slabs_from(start_slot, 1, fill).map(|slots| slots[0])
    }

    /// Back the `count` lowest free slots with granules of the pool in one
    /// batch, growing the pool outside locks as needed (admitted by its entry),
    /// with bytes as `fill` says. Zeroing of non-fresh device granules and
    /// table repointing are batched into a single submission. On refusal (too
    /// few free slots, or pool growth/submission failure), no slot is backed
    /// and any already-claimed granules are returned cleanly. Never waits on
    /// device work.
    pub fn add_slabs(&self, count: usize, fill: SlabFill) -> Result<Vec<usize>, TensorError> {
        self.add_slabs_from(0, count, fill)
    }

    /// Like [`Self::add_slabs`], skipping slots below `start_slot`.
    pub fn add_slabs_from(&self, start_slot: usize, count: usize, fill: SlabFill) -> Result<Vec<usize>, TensorError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let slots = &self.slots;
        let pool = slots.pool.as_ref().expect("a store that adds slabs is a pool's");
        // Serialize mutations under `mutate` while keeping `slabs` a leaf lock:
        // `region_view` (called by request service to answer parked GPU kernels)
        // only acquires `slabs`, so it never blocks behind `pool.grow_once()`,
        // `moves::submit()`, or `slots.point_many()` (which may wait on
        // `device.native.order` or CUDA driver allocation).
        let _mutate = slots.mutate();
        let free_slots: Vec<usize> = {
            let slabs = slots.slabs();
            (start_slot..slots.capacity)
                .filter(|slot| !slabs.slots.contains_key(slot))
                .take(count)
                .collect()
        };
        if free_slots.len() < count {
            return Err(TensorError::SlabLayout("all slab slots are backed".into()));
        }
        struct ClaimedSlab {
            slot: usize,
            address: u64,
            base: u64,
            fresh: bool,
            block: Arc<Allocation>,
            hold: Arc<SlabHold>,
        }
        // Any already-claimed granules drop their `SlabHold` -> `GranuleHold`
        // if a subsequent grow, zero, or repoint fails, returning them cleanly.
        let mut claimed = Vec::with_capacity(count);
        let mut next = 0;
        while next < free_slots.len() {
            {
                let mut state = pool.state();
                while next < free_slots.len() {
                    let slot = free_slots[next];
                    let holder = Holder { store: slots.id, slot };
                    let Some(Claimed { granule, address, zero: fresh }) = state.granules.take(holder) else {
                        break;
                    };
                    let block = state.granules.block(granule.block).allocation.clone();
                    let hold = SlabHold::new(
                        slots.id,
                        slot,
                        Some(GranuleHold { pool: pool.clone(), granule }),
                        None,
                    );
                    let base = u64::from(granule.index) * pool.granule;
                    claimed.push(ClaimedSlab { slot, address, base, fresh, block, hold });
                    next += 1;
                }
            }
            if next < free_slots.len() {
                // Neither `slots.slabs()` nor `pool.state()` is held while growing,
                // so no driver call runs under a lock. Growth is single-flight
                // through `PoolShared::grow_once`: concurrent callers wait for the
                // active growth to install and then re-check for a free granule
                // rather than over-admitting a second block.
                pool.grow_once(fill).map_err(TensorError::Execution)?;
            }
        }
        let mut copies = Vec::new();
        if fill == SlabFill::Zeroed {
            // No work in flight reads a claimed granule: its last reader ended.
            // The host zeroes storage it addresses; else the pool's absent
            // granule, zero, is copied over all non-fresh granules in one
            // batched submission together with the table repoint, never a
            // waited staging write.
            for item in &claimed {
                if !item.fresh {
                    match item.block.storage().host_address() {
                        Some(_) => crate::driver::write_zeros(item.block.storage(), item.base, slots.slab_bytes)?,
                        None => copies.push(MoveStep::Copy {
                            source: &pool.absent.allocation,
                            source_offset: 0,
                            destination: &item.block,
                            destination_offset: item.base,
                            bytes: slots.slab_bytes,
                        }),
                    }
                }
            }
        }
        if !copies.is_empty() {
            // Batch the zeroing copies before the table word writes in one
            // ordered submission and record its completion in `repointed` so
            // later host table writes cannot overtake it.
            let dirty = slots.pending_absent_excluding(|slot| claimed.iter().any(|item| item.slot == slot));
            copies.reserve((claimed.len() + dirty.len()) * slots.offsets.len());
            for item in &claimed {
                for (region, &region_offset) in slots.offsets.iter().enumerate() {
                    copies.push(MoveStep::Word {
                        destination: &slots.table,
                        offset: slots.entry(region, item.slot),
                        value: item.address + region_offset,
                    });
                }
            }
            for &slot in &dirty {
                for (region, &region_offset) in slots.offsets.iter().enumerate() {
                    copies.push(MoveStep::Word {
                        destination: &slots.table,
                        offset: slots.entry(region, slot),
                        value: slots.absent + region_offset,
                    });
                }
            }
            let mut repointed = slots.repointed();
            let completion = moves::submit(&slots.device, &slots.table, &copies)?;
            if completion.is_some() {
                slots.device_repoints.fetch_add(1, Ordering::Release);
            }
            *repointed = completion;
            slots.clear_pending_absent(claimed.iter().map(|item| item.slot).chain(dirty));
        } else {
            let updates: Vec<(usize, u64)> = claimed.iter().map(|item| (item.slot, item.address)).collect();
            slots.point_many(&updates, PointKind::Fresh)?;
        }
        {
            let mut slabs = slots.slabs();
            let added = claimed.len();
            for item in claimed {
                let slot = item.slot;
                slabs.insert(
                    slot,
                    Slab::new(
                        slots.offsets.iter().map(|offset| (item.block.clone(), item.base + offset)).collect(),
                        item.hold,
                    ),
                );
                slots.backed[slot].store(true, Ordering::Release);
            }
            slots.backed_count.fetch_add(added, Ordering::Release);
            slots.generation.fetch_add(1, Ordering::AcqRel);
        }
        Ok(free_slots)
    }

    /// Back `count` slots starting at `start_slot` by aliasing contiguous slices
    /// of `backing` (stride `slot_stride_bytes >= self.slab_bytes`).
    ///
    /// Aliased slots hold `Arc<Allocation>` references to `backing` with
    /// `granule: None` (outside the pool's granule tracker, never migrated or
    /// returned to the pool), and point their device address-table entries at
    /// `backing_address + i * slot_stride_bytes + region_offset`.
    ///
    /// Intended for flight-serialized scratch shared across multiple `SlabStore`
    /// groups that never execute concurrently.
    pub fn alias_buffer_from(
        &self,
        start_slot: usize,
        count: usize,
        backing: &TensorInner,
        slot_stride_bytes: u64,
    ) -> Result<Vec<usize>, TensorError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let slots = &self.slots;
        if !Arc::ptr_eq(backing.device(), &slots.device) {
            return Err(TensorError::SlabLayout("aliased backing tensor is on a different device".into()));
        }
        if backing.is_slab_view() || backing.slab_hold().is_some() {
            return Err(TensorError::SlabLayout("aliased backing tensor must not be a slab view".into()));
        }
        if slot_stride_bytes < slots.slab_bytes {
            return Err(TensorError::SlabLayout(format!(
                "aliased slot stride {slot_stride_bytes} is smaller than slab size {}",
                slots.slab_bytes
            )));
        }
        let end_slot = start_slot
            .checked_add(count)
            .ok_or_else(|| TensorError::SlabLayout("aliased slot range overflows".into()))?;
        if end_slot > slots.capacity {
            return Err(TensorError::SlabLayout(format!(
                "aliased slot range {start_slot}..{end_slot} exceeds slab capacity {}",
                slots.capacity
            )));
        }
        let needed = (count as u64)
            .checked_mul(slot_stride_bytes)
            .ok_or_else(|| TensorError::SlabLayout("aliased backing byte size overflows".into()))?;
        if backing.byte_len() < needed {
            return Err(TensorError::SlabLayout(format!(
                "aliased backing tensor has {} bytes but {count} x {slot_stride_bytes} = {needed} are required",
                backing.byte_len()
            )));
        }
        let _mutate = slots.mutate();
        {
            let slabs = slots.slabs();
            for slot in start_slot..end_slot {
                if slabs.slots.contains_key(&slot) {
                    return Err(TensorError::SlabLayout(format!("aliased slot {slot} is already backed")));
                }
            }
        }
        let allocation = backing.allocation().clone();
        let backing_offset = backing.byte_offset();
        let updates: Vec<(usize, u64)> = (0..count)
            .map(|i| {
                let slot = start_slot + i;
                let base = backing_offset + (i as u64) * slot_stride_bytes;
                let address = slots.device.allocation_address(&allocation, base);
                (slot, address)
            })
            .collect();
        slots.point_many(&updates, PointKind::Fresh)?;
        {
            let mut slabs = slots.slabs();
            for i in 0..count {
                let slot = start_slot + i;
                let base = backing_offset + (i as u64) * slot_stride_bytes;
                let hold = SlabHold::new(slots.id, slot, None, None);
                slabs.insert(
                    slot,
                    Slab::new(
                        slots.offsets.iter().map(|offset| (allocation.clone(), base + offset)).collect(),
                        hold,
                    ),
                );
                slots.backed[slot].store(true, Ordering::Release);
            }
            slots.backed_count.fetch_add(count, Ordering::Release);
            slots.generation.fetch_add(1, Ordering::AcqRel);
        }
        Ok((start_slot..end_slot).collect())
    }

    /// Permute backed slots according to `moves` (`(from_slot, to_slot)` pairs)
    /// while no device work or external views hold those slots.
    ///
    /// - Chains and cycles consisting strictly of pool-backed slots (`>= lent`)
    ///   are permuted in O(1) with **zero weight-byte copies** by swapping slab
    ///   ownership, rebinding pool granule holders, and issuing one batched
    ///   table repoint (`point_many`).
    /// - Chains and cycles touching fixed lent slots (`< lent`) copy region
    ///   bytes in hazard-free waves via `moves::submit_multi_domain` (working
    ///   across CUDA, Metal, Vulkan, and CPU), using `scratch_slot` when a
    ///   closed cycle needs a scratch slab or a single transient `slab_bytes`
    ///   allocation through `charges` if no free slot exists.
    pub fn permute_slots(
        &self,
        moves: &[(usize, usize)],
        scratch_slot: Option<usize>,
        charges: &Charges,
    ) -> Result<(), TensorError> {
        let never_stop = AtomicBool::new(false);
        let _ = self.permute_slots_until(moves, scratch_slot, charges, &never_stop)?;
        Ok(())
    }

    /// Preemptible variant of [`Self::permute_slots`]: polls `stop` before
    /// starting, between `<= 16 MiB` copy-chain waves, and between copy-cycle
    /// steps, waiting for each submitted wave to complete before returning the
    /// exact `(from_slot, to_slot)` moves physically completed on the device.
    ///
    /// When a `< lent` closed cycle is preempted mid-way and `scratch_slot` is
    /// a free backed slot not in `moves`, the cycle's tail occupant is left
    /// parked in `scratch_slot` and reported as `(tail, scratch_slot)` alongside
    /// the completed backwards shifts so the caller's slot map stays 100%
    /// consistent and resumes as an open chain on the next idle pass.
    pub fn permute_slots_until(
        &self,
        moves: &[(usize, usize)],
        scratch_slot: Option<usize>,
        charges: &Charges,
        stop: &AtomicBool,
    ) -> Result<Vec<(usize, usize)>, TensorError> {
        self.permute_slots_with_stop(moves, scratch_slot, charges, || stop.load(Ordering::Acquire))
    }

    fn permute_slots_with_stop(
        &self,
        moves: &[(usize, usize)],
        scratch_slot: Option<usize>,
        charges: &Charges,
        mut should_stop: impl FnMut() -> bool,
    ) -> Result<Vec<(usize, usize)>, TensorError> {
        let filtered: Vec<(usize, usize)> = moves.iter().copied().filter(|&(from, to)| from != to).collect();
        if filtered.is_empty() {
            return Ok(Vec::new());
        }
        let slots = &self.slots;
        let mut forward: BTreeMap<usize, usize> = BTreeMap::new();
        let mut incoming: BTreeSet<usize> = BTreeSet::new();
        for &(from, to) in &filtered {
            if from >= slots.capacity || to >= slots.capacity {
                return Err(TensorError::SlabLayout(format!(
                    "permute_slots ({from} -> {to}) exceeds slab capacity {}",
                    slots.capacity
                )));
            }
            if forward.insert(from, to).is_some() {
                return Err(TensorError::SlabLayout(format!("duplicate permute_slots source {from}")));
            }
            if !incoming.insert(to) {
                return Err(TensorError::SlabLayout(format!("duplicate permute_slots destination {to}")));
            }
        }
        if should_stop() {
            return Ok(Vec::new());
        }
        // Decompose into disjoint open chains (from not in incoming) and closed cycles.
        let mut visited: BTreeSet<usize> = BTreeSet::new();
        let mut pointer_cycles: Vec<Vec<usize>> = Vec::new();
        let mut copy_chains: Vec<Vec<usize>> = Vec::new();
        let mut copy_cycles: Vec<Vec<usize>> = Vec::new();
        for &start in forward.keys() {
            if incoming.contains(&start) || visited.contains(&start) {
                continue;
            }
            let mut chain = vec![start];
            visited.insert(start);
            let mut cur = start;
            while let Some(&next) = forward.get(&cur) {
                chain.push(next);
                visited.insert(next);
                cur = next;
            }
            if chain.iter().all(|&s| s >= slots.lent) && slots.pool.is_some() {
                // Close open chain `s_0 -> ... -> s_k` (where `s_k` is free) into
                // a zero-copy granule rotation `s_0 -> ... -> s_k -> s_0`.
                pointer_cycles.push(chain);
            } else {
                copy_chains.push(chain);
            }
        }
        for &start in forward.keys() {
            if visited.contains(&start) {
                continue;
            }
            let mut cycle = Vec::new();
            let mut cur = start;
            while visited.insert(cur) {
                cycle.push(cur);
                cur = forward[&cur];
            }
            if cycle.len() >= 2 {
                if cycle.iter().all(|&s| s >= slots.lent) && slots.pool.is_some() {
                    pointer_cycles.push(cycle);
                } else {
                    copy_cycles.push(cycle);
                }
            }
        }

        let _mutate = slots.mutate();

        // Wait for any pending adopt fences on touched slots outside `slabs`.
        let adopt_fences: Vec<Arc<AdoptFence>> = {
            let slabs = slots.slabs();
            visited
                .iter()
                .filter_map(|slot| slabs.slots.get(slot)?.hold.adopt.clone())
                .collect()
        };
        for fence in adopt_fences {
            if should_stop() {
                return Ok(Vec::new());
            }
            fence.wait()?;
        }

        let mut completed: Vec<(usize, usize)> = Vec::with_capacity(filtered.len());

        // Phase 1: Zero-copy pointer-table swaps for all pure `>= lent` cycles.
        if !pointer_cycles.is_empty() {
            if should_stop() {
                return Ok(completed);
            }
            let pool = slots.pool.as_ref().expect("pointer_cycles require a pool");
            let mut rebinds: Vec<(GranuleId, usize)> = Vec::new();
            let mut updates: Vec<(usize, u64)> = Vec::new();
            {
                let slabs = slots.slabs();
                for cycle in &pointer_cycles {
                    for (i, &from) in cycle.iter().enumerate() {
                        let to = cycle[(i + 1) % cycle.len()];
                        let slab = slabs.slots.get(&from).ok_or_else(|| {
                            TensorError::SlabLayout(format!("permute_slots slot {from} is not backed"))
                        })?;
                        if Arc::strong_count(&slab.hold) != 1 {
                            return Err(TensorError::SlabLayout(format!(
                                "permute_slots slot {from} still has active views"
                            )));
                        }
                        let granule = slab.granule().ok_or_else(|| {
                            TensorError::SlabLayout(format!(
                                "permute_slots slot {from} is not pool-backed"
                            ))
                        })?;
                        let base_address = slots
                            .device
                            .allocation_address(&slab.regions[0].0, slab.regions[0].1 - slots.offsets[0]);
                        rebinds.push((granule, to));
                        updates.push((to, base_address));
                    }
                }
            }
            // Repoint the slab address table first so any `point_many` error
            // leaves `pool` granule holders, `slabs`, and `generation`
            // completely untouched.
            slots.point_many(&updates, PointKind::Live)?;
            // Update pool granule holder records (leaf lock, never nested with `slabs`).
            {
                let mut state = pool.state();
                for &(granule, to) in &rebinds {
                    state.granules.rebind_holder(granule, Holder { store: slots.id, slot: to });
                }
            }
            // Rotate `Slab` ownership in `slabs` without dropping any `GranuleHold`.
            {
                let mut slabs = slots.slabs();
                for cycle in &pointer_cycles {
                    let taken: Vec<Slab> = cycle
                        .iter()
                        .map(|&slot| slabs.take(slot).expect("validated backed above"))
                        .collect();
                    for (i, slab) in taken.into_iter().enumerate() {
                        let to = cycle[(i + 1) % cycle.len()];
                        let inner = Arc::try_unwrap(slab.hold)
                            .ok()
                            .expect("validated strong_count == 1 under mutate lock");
                        let hold = SlabHold::new(inner.store, to, inner.granule, inner.adopt);
                        slabs.insert(to, Slab::new(slab.regions, hold));
                    }
                }
                slots.generation.fetch_add(1, Ordering::AcqRel);
            }
            for cycle in &pointer_cycles {
                for (i, &from) in cycle.iter().enumerate() {
                    let to = cycle[(i + 1) % cycle.len()];
                    if forward.get(&from) == Some(&to) {
                        completed.push((from, to));
                    }
                }
            }
        }

        // Phase 2: Hazard-free, `<= 16 MiB` preemptible wave copies for any chains/cycles touching `0..lent`.
        if !copy_chains.is_empty() || !copy_cycles.is_empty() {
            const MAX_COPY_WAVE_BYTES: u64 = 16 * 1024 * 1024;
            let region_bytes: Vec<u64> = self
                .geometry
                .regions
                .iter()
                .map(|(rep, row_shape, _)| {
                    let mut extents = Vec::with_capacity(row_shape.len() + 1);
                    extents.push(self.geometry.rows_per_slab);
                    extents.extend_from_slice(row_shape);
                    crate::layout::canonical(*rep, &extents).map(|layout| layout.byte_len)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let slot_copy_bytes = region_bytes.iter().copied().sum::<u64>().max(1);
            let max_pairs_per_wave = (MAX_COPY_WAVE_BYTES / slot_copy_bytes).max(1) as usize;

            let usable_scratch = scratch_slot.filter(|&s| s < slots.capacity && !visited.contains(&s));
            let mut slot_regions: BTreeMap<usize, Vec<(Arc<Allocation>, u64)>> = BTreeMap::new();
            {
                let slabs = slots.slabs();
                for &slot in copy_chains.iter().flatten().chain(copy_cycles.iter().flatten()) {
                    if slot_regions.contains_key(&slot) {
                        continue;
                    }
                    let slab = slabs.slots.get(&slot).ok_or_else(|| {
                        TensorError::SlabLayout(format!("permute_slots copy slot {slot} is not backed"))
                    })?;
                    slot_regions.insert(slot, slab.regions.clone());
                }
                if let Some(scratch) = usable_scratch {
                    if let Some(slab) = slabs.slots.get(&scratch) {
                        slot_regions.insert(scratch, slab.regions.clone());
                    }
                }
            }
            let scratch_is_slot = usable_scratch.is_some_and(|s| slot_regions.contains_key(&s));

            let submit_copy_wave = |pairs: &[(&[(Arc<Allocation>, u64)], &[(Arc<Allocation>, u64)])]| -> Result<Option<Arc<dyn DeviceCompletion>>, TensorError> {
                let mut domains: Vec<&Arc<Allocation>> = Vec::new();
                let mut steps: Vec<MoveStep<'_>> = Vec::with_capacity(pairs.len() * region_bytes.len());
                for &(src, dst) in pairs {
                    for (r, &bytes) in region_bytes.iter().enumerate() {
                        if bytes == 0 {
                            continue;
                        }
                        domains.push(&src[r].0);
                        domains.push(&dst[r].0);
                        steps.push(MoveStep::Copy {
                            source: &src[r].0,
                            source_offset: src[r].1,
                            destination: &dst[r].0,
                            destination_offset: dst[r].1,
                            bytes,
                        });
                    }
                }
                Ok(moves::submit_multi_domain(&slots.device, &domains, &steps)?)
            };

            let mut stopped = false;
            // Open chains: copy backwards in bounded `<= 16 MiB` waves, waiting on each
            // wave before recording its edges and polling `should_stop`.
            let max_chain_steps = copy_chains.iter().map(|c| c.len().saturating_sub(1)).max().unwrap_or(0);
            'chains: for step in 0..max_chain_steps {
                let mut step_edges: Vec<(usize, usize)> = Vec::new();
                for chain in &copy_chains {
                    let edges = chain.len() - 1;
                    if step < edges {
                        let idx = edges - 1 - step;
                        step_edges.push((chain[idx], chain[idx + 1]));
                    }
                }
                for chunk in step_edges.chunks(max_pairs_per_wave) {
                    if should_stop() {
                        stopped = true;
                        break 'chains;
                    }
                    let wave: Vec<(&[(Arc<Allocation>, u64)], &[(Arc<Allocation>, u64)])> = chunk
                        .iter()
                        .map(|&(src, dst)| (slot_regions[&src].as_slice(), slot_regions[&dst].as_slice()))
                        .collect();
                    if let Some(completion) = submit_copy_wave(&wave)? {
                        completion.ended()?;
                    }
                    completed.extend_from_slice(chunk);
                }
            }
            // Closed cycles touching `< lent`: save last -> scratch, shift backwards, restore scratch -> first.
            // When `scratch_is_slot`, preemption can stop after any single slab copy by leaving `last`
            // parked in `usable_scratch` and reporting `(last, scratch)` + the completed shifts.
            if !stopped && !copy_cycles.is_empty() {
                let transient_scratch: Option<Vec<(Arc<Allocation>, u64)>> = if !scratch_is_slot {
                    if should_stop() {
                        return Ok(completed);
                    }
                    let alloc = charges.allocate_contract(
                        Contract::DeviceOnly,
                        slots.slab_bytes,
                        self.geometry.slab_alignment,
                        None,
                    )?;
                    Some(slots.offsets.iter().map(|&offset| (alloc.clone(), offset)).collect())
                } else {
                    None
                };
                let scratch_regions: &[(Arc<Allocation>, u64)] = match &transient_scratch {
                    Some(regs) => regs.as_slice(),
                    None => slot_regions[&usable_scratch.expect("validated above")].as_slice(),
                };
                'cycles: for cycle in &copy_cycles {
                    if should_stop() {
                        break 'cycles;
                    }
                    let last = cycle[cycle.len() - 1];
                    if let Some(completion) =
                        submit_copy_wave(&[(slot_regions[&last].as_slice(), scratch_regions)])?
                    {
                        completion.ended()?;
                    }
                    let mut shifted: Vec<(usize, usize)> = Vec::with_capacity(cycle.len() - 1);
                    let mut cycle_preempted = false;
                    for idx in (0..cycle.len() - 1).rev() {
                        if scratch_is_slot && should_stop() {
                            cycle_preempted = true;
                            break;
                        }
                        let src = cycle[idx];
                        let dst = cycle[idx + 1];
                        if let Some(completion) =
                            submit_copy_wave(&[(slot_regions[&src].as_slice(), slot_regions[&dst].as_slice())])?
                        {
                            completion.ended()?;
                        }
                        shifted.push((src, dst));
                    }
                    if cycle_preempted || (scratch_is_slot && should_stop()) {
                        let scratch = usable_scratch.expect("scratch_is_slot implies usable_scratch");
                        completed.push((last, scratch));
                        completed.extend(shifted);
                        break 'cycles;
                    }
                    if let Some(completion) =
                        submit_copy_wave(&[(scratch_regions, slot_regions[&cycle[0]].as_slice())])?
                    {
                        completion.ended()?;
                    }
                    completed.push((last, cycle[0]));
                    completed.extend(shifted);
                }
            }
        }
        Ok(completed)
    }

    /// Free slot `slot`: its entries name the absent slab from now, and its
    /// granule leaves the store once no view of it remains, claimable once
    /// the pool's work submitted by then completes. Never waits on device
    /// work; work in flight may still read the slab, which stays whole until
    /// it completes. False for a free slot; refused for a lent one.
    pub fn free_slab(&self, slot: usize) -> Result<bool, TensorError> {
        self.free_slabs(&[slot]).map(|freed| freed > 0)
    }

    /// Free every backed slot in `indices` in one batched table repoint: each
    /// slot's entries name the absent slab and its granule leaves the store
    /// once no view of it remains, claimable once the pool's work submitted by
    /// then completes.
    ///
    /// If repointing the device address table fails with a device/driver error
    /// (for example a Vulkan `DeviceRefused` under memory pressure), the
    /// absent-slab table repoint is deferred onto `Slots::pending_absent` and
    /// registered with `DeviceInner::pending_slab_repairs` (flushed before the
    /// next device compute submission, table read, or table repoint), while the
    /// slabs and their granules are freed immediately so empty pool blocks can
    /// be returned to relieve memory pressure. Refused (`SlabLayout`) if any
    /// index is a lent slot.
    pub fn free_slabs(&self, indices: &[usize]) -> Result<usize, TensorError> {
        let slots = &self.slots;
        for &slot in indices {
            if slot < slots.lent {
                return Err(TensorError::SlabLayout(format!("slab {slot} is lent, never freed")));
            }
        }
        if indices.is_empty() {
            return Ok(0);
        }
        let _mutate = slots.mutate();
        let present: Vec<usize> = {
            let slabs = slots.slabs();
            let mut unique = BTreeSet::new();
            for &slot in indices {
                if slabs.slots.contains_key(&slot) {
                    unique.insert(slot);
                }
            }
            unique.into_iter().collect()
        };
        if present.is_empty() {
            return Ok(0);
        }
        let updates: Vec<(usize, u64)> = present.iter().map(|&slot| (slot, slots.absent)).collect();
        if let Err(error) = slots.point_many(&updates, PointKind::Live) {
            tracing::warn!(
                slots = present.len(),
                "deferring absent-slab table repoint for freed slots after device error: {error}"
            );
            slots.defer_absent_repoints(&present);
        }
        let removed: Vec<Slab> = {
            let mut slabs = slots.slabs();
            let mut removed = Vec::with_capacity(present.len());
            for &slot in &present {
                if let Some(slab) = slabs.take(slot) {
                    slots.backed[slot].store(false, Ordering::Release);
                    removed.push(slab);
                }
            }
            if !removed.is_empty() {
                slots.backed_count.fetch_sub(removed.len(), Ordering::Release);
                slots.generation.fetch_add(1, Ordering::AcqRel);
            }
            removed
        };
        let count = removed.len();
        drop(removed);
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::DeviceQueue;

    /// Work in flight on a pool until the test ends it, recording each
    /// thread that waited on it.
    #[derive(Default)]
    struct Flight {
        done: Mutex<bool>,
        ended: Condvar,
        waiters: Mutex<Vec<std::thread::ThreadId>>,
    }

    impl Flight {
        fn complete(&self) {
            *self.done.lock().unwrap() = true;
            self.ended.notify_all();
        }
    }

    struct InFlight(Arc<Flight>);

    impl DeviceCompletion for InFlight {
        fn completed(&self) -> Result<bool, ExecutionError> {
            Ok(*self.0.done.lock().unwrap())
        }

        fn ended(&self) -> Result<(), ExecutionError> {
            self.0.waiters.lock().unwrap().push(std::thread::current().id());
            let mut done = self.0.done.lock().unwrap();
            while !*done {
                done = self.0.ended.wait(done).unwrap();
            }
            Ok(())
        }
    }

    /// A vacate spends only the enqueue of its moves beside the pool's work
    /// in flight: the shrink's thread never waits for that work, the moved
    /// slab's bytes survive at its new granule, its table names that granule
    /// for later work, and the emptied block, returned at once, is released
    /// to the OS once the work that may still read its old granule
    /// completes, from that completion.
    #[test]
    fn a_vacate_enqueues_its_moves_beside_work_in_flight_and_releases_the_block_behind_them() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18);
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&crate::memory::Charges::tally(&device), &pool, geometry, &[]).unwrap();
        for _ in 0..8 {
            slabs.add_slab(SlabFill::Zeroed).unwrap();
        }
        assert_eq!(tally.held(), absent + 2 * block, "slots 0..4 fill the older block, 4..8 the newer");
        let image = (0..8i32).flat_map(|value| (value + 1).to_le_bytes()).collect::<Vec<_>>();
        let moved = slabs.slab_region(7, 0).unwrap().unwrap();
        moved.write_from_host(&image).unwrap();
        let old_address = moved.device_address();
        drop(moved);
        // A shrink frees a slot of the older block and three of the newer:
        // neither empties, and the newer's last slab moves into the older.
        for slot in [1, 4, 5, 6] {
            assert!(slabs.free_slab(slot).unwrap());
        }
        let flight = Arc::new(Flight::default());
        pool.0.absent.allocation.record_device_use(DeviceQueue::Transfer(0), Arc::new(InFlight(flight.clone())), false);

        assert_eq!(pool.return_freed(4 * granule).unwrap(), block, "the emptied block is returned");
        assert!(
            !flight.waiters.lock().unwrap().contains(&std::thread::current().id()),
            "the shrink's thread never waits for the work in flight"
        );
        let view = slabs.slab_region(7, 0).unwrap().unwrap();
        assert_eq!(view.read_to_host().unwrap(), image, "the slab's bytes survive the move");
        let new_address = view.device_address();
        assert_ne!(new_address, old_address, "the slab lies in another granule");
        let table = slabs.table(0).unwrap().read_to_host().unwrap();
        let entry = |slot: usize| {
            let at = (slabs.slots.entry(0, slot) - slabs.slots.region_offset(0)) as usize;
            u64::from_le_bytes(table[at..at + 8].try_into().unwrap())
        };
        assert_eq!(entry(7), new_address, "later work reads the slab at its new granule");
        drop(view);
        assert_eq!(tally.held(), absent + 2 * block, "the old granule may be read until the work in flight completes");
        assert_eq!(pool.held_bytes(), tally.held());

        flight.complete();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while tally.held() != absent + block {
            assert!(std::time::Instant::now() < deadline, "the emptied block is released once the work in flight completes");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(pool.held_bytes(), tally.held());
        assert_eq!(pool.return_freed(0).unwrap(), 0, "a returned block is never returned again");
    }

    /// A viewed slab in the emptiest block pins only that block: `return_freed`
    /// skips it and vacates another eligible block instead of returning 0.
    #[test]
    fn return_freed_skips_viewed_block_and_vacates_another() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18);
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 48,
            capacity: 12,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&crate::memory::Charges::tally(&device), &pool, geometry, &[]).unwrap();
        for _ in 0..12 {
            slabs.add_slab(SlabFill::Zeroed).unwrap();
        }
        assert_eq!(tally.held(), absent + 3 * block);
        // Free 2 slabs in each of the 3 blocks (6 free total, 2 live per block).
        for slot in [0, 1, 4, 5, 8, 9] {
            assert!(slabs.free_slab(slot).unwrap());
        }
        // Pin one live slab in the newest block (slots 8..12).
        let pinned = slabs.slab_region(11, 0).unwrap().unwrap();
        assert_eq!(pool.return_freed(4 * granule).unwrap(), block, "skips the pinned block and vacates block 1");
        pool.wait_release_idle();
        assert_eq!(tally.held(), absent + 2 * block);
        drop(pinned);
    }

    /// A block holding both live slabs and fenced (recently freed) slabs
    /// vacates when enough free granules exist elsewhere, returning its bytes
    /// immediately and dropping to the OS once the in-flight work completes.
    #[test]
    fn return_freed_vacates_block_with_fenced_granules() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18);
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&crate::memory::Charges::tally(&device), &pool, geometry, &[]).unwrap();
        for _ in 0..8 {
            slabs.add_slab(SlabFill::Zeroed).unwrap();
        }
        // Free 2 slots in block 0 while idle (immediately Free).
        for slot in [0, 1] {
            assert!(slabs.free_slab(slot).unwrap());
        }
        // Now put work in flight and free 2 slots in block 1 (Fenced).
        let flight = Arc::new(Flight::default());
        pool.0.absent.allocation.record_device_use(DeviceQueue::Transfer(0), Arc::new(InFlight(flight.clone())), false);
        for slot in [4, 5] {
            assert!(slabs.free_slab(slot).unwrap());
        }
        // Block 1 has 2 live + 2 fenced; block 0 has 2 free elsewhere.
        assert_eq!(pool.return_freed(2 * granule).unwrap(), block, "block 1 vacates its 2 live slabs into block 0");
        assert_eq!(tally.held(), absent + 2 * block, "block 1 waits for the in-flight work before dropping");
        flight.complete();
        pool.join_waiters();
        assert_eq!(tally.held(), absent + block, "block 1 releases once the flight completes");
    }

    /// `Pool::releasing()` stays true while blocks await an in-flight fence
    /// and `Pool::wake_on_release` fires once the flight completes and the
    /// block has physically dropped; when idle, `wake_on_release` fires
    /// immediately.
    #[test]
    fn wake_on_release_fires_after_flight_completes_and_releasing_clears() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18);
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&crate::memory::Charges::tally(&device), &pool, geometry, &[]).unwrap();
        for _ in 0..8 {
            slabs.add_slab(SlabFill::Zeroed).unwrap();
        }
        assert!(!pool.releasing(), "idle pool is not releasing");
        let immediate = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let immediate_flag = immediate.clone();
        pool.wake_on_release(move || immediate_flag.store(true, Ordering::Release));
        assert!(immediate.load(Ordering::Acquire), "wake_on_release fires immediately when idle");

        // Free all 4 granules of block 1 while a flight is active on the pool.
        struct CompleteOnDrop(Arc<Flight>);
        impl Drop for CompleteOnDrop {
            fn drop(&mut self) {
                self.0.complete();
            }
        }
        let flight = Arc::new(Flight::default());
        let guard = CompleteOnDrop(flight.clone());
        pool.0.absent.allocation.record_device_use(DeviceQueue::Transfer(0), Arc::new(InFlight(flight.clone())), false);
        for slot in 4..8 {
            assert!(slabs.free_slab(slot).unwrap());
        }
        assert_eq!(pool.return_freed(block).unwrap(), block, "block 1 marks returning and awaits flight");
        assert!(pool.releasing(), "pool reports releasing while await_owed waits on flight");

        let woken = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let woken_flag = woken.clone();
        pool.wake_on_release(move || woken_flag.store(true, Ordering::Release));
        assert!(!woken.load(Ordering::Acquire), "waker waits until flight completes and block drops");

        drop(guard);
        pool.join_waiters();
        assert!(woken.load(Ordering::Acquire), "waker fired once releasing cleared");
        assert!(!pool.releasing(), "pool is no longer releasing once block dropped");
        assert_eq!(tally.held(), absent + block, "block 1 physically dropped to the tally");
    }

    /// `add_slabs` backs the lowest free slots in a single batch (crossing
    /// block boundaries and reusing freed gaps), zeroes recycled granules when
    /// asked, updates the table entries for every region, and keeps
    /// `backed_count` in lockstep with `backed().len()`.
    #[test]
    fn add_slabs_batches_lowest_free_slots_and_tracks_backed_count() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18); // 4 granules per block
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: 2 * BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0), (i32s, vec![2], BLOCK_ALIGNMENT)],
        };
        let slabs = SlabStore::in_pool(&crate::memory::Charges::tally(&device), &pool, geometry, &[]).unwrap();
        assert_eq!(slabs.backed_count(), 0);
        assert!(slabs.add_slabs(0, SlabFill::Unwritten).unwrap().is_empty());
        assert_eq!(slabs.backed_count(), 0);

        // Claim 6 slabs across 2 blocks in one batch.
        let added = slabs.add_slabs(6, SlabFill::Zeroed).unwrap();
        assert_eq!(added, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(slabs.backed_count(), 6);
        assert_eq!(slabs.backed(), vec![0, 1, 2, 3, 4, 5]);

        // Dirty slots 1 and 4, then free them and reclaim with SlabFill::Zeroed.
        let dirty = vec![0x5au8; 32];
        for slot in [1, 4] {
            slabs.slab_region(slot, 0).unwrap().unwrap().write_from_host(&dirty).unwrap();
            assert!(slabs.free_slab(slot).unwrap());
        }
        assert_eq!(slabs.backed_count(), 4);

        let refilled = slabs.add_slabs(3, SlabFill::Zeroed).unwrap();
        assert_eq!(refilled, vec![1, 4, 6]);
        assert_eq!(slabs.backed_count(), 7);
        for &slot in &refilled {
            let bytes = slabs.slab_region(slot, 0).unwrap().unwrap().read_to_host().unwrap();
            assert!(bytes.iter().all(|&b| b == 0), "recycled slot {slot} is zeroed");
        }
        // Requesting more than remaining capacity fails without modifying state.
        assert!(slabs.add_slabs(2, SlabFill::Unwritten).is_err());
        assert_eq!(slabs.backed_count(), 7);
    }

    /// When a pool growth is refused partway through `add_slabs`, no slot is
    /// backed and every granule already claimed for the batch is returned to
    /// the pool without leaking.
    #[test]
    fn add_slabs_rolls_back_claimed_granules_on_refusal() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let (granule, block) = (1 << 16, 1 << 18); // 4 granules per block
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent = tally.held();
        // Allow exactly one block beyond the absent granule (4 granules total).
        tally.bound(absent + block);
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&crate::memory::Charges::tally(&device), &pool, geometry, &[]).unwrap();
        // Claim 2 slabs (2 granules remain free in block 0).
        assert_eq!(slabs.add_slabs(2, SlabFill::Unwritten).unwrap(), vec![0, 1]);
        assert_eq!(slabs.backed_count(), 2);
        assert_eq!(pool.free_granules(), 2);

        // Requesting 4 more needs a second block, which the tally refuses.
        assert!(slabs.add_slabs(4, SlabFill::Unwritten).is_err());
        assert_eq!(slabs.backed_count(), 2, "no slot backed on refusal");
        assert_eq!(slabs.backed(), vec![0, 1]);
        assert_eq!(pool.free_granules(), 2, "already-claimed granules returned cleanly");

        // The 2 remaining granules are still claimable.
        assert_eq!(slabs.add_slabs(2, SlabFill::Unwritten).unwrap(), vec![2, 3]);
        assert_eq!(slabs.backed_count(), 4);
        assert_eq!(pool.free_granules(), 0);
    }

    /// A granule whose slot was freed or whose store was dropped while a
    /// detached `TensorInner` view still pins its `GranuleHold` causes
    /// `vacate_emptiest` to unvacate and skip that block cleanly instead of
    /// panicking in `GranulePool::vacated`.
    #[test]
    fn vacate_skips_block_when_freed_slot_or_dropped_store_still_pinned_by_view() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18); // 4 granules per block
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 48,
            capacity: 12,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&Charges::tally(&device), &pool, geometry.clone(), &[]).unwrap();
        slabs.add_slabs(12, SlabFill::Zeroed).unwrap();
        assert_eq!(tally.held(), absent + 3 * block);

        // Case 1: freed slot still pinned by a detached view in block 2 (slots 8..12).
        for slot in [0, 1, 4, 5, 8, 9, 10] {
            assert!(slabs.free_slab(slot).unwrap());
        }
        let detached_freed = slabs.slab_region(11, 0).unwrap().unwrap();
        assert!(slabs.free_slab(11).unwrap());
        // Block 2 has 1 held granule (slot 11's detached view) and 3 free;
        // `adopt` returns `Adopted::Left`, so `try_vacated` must unvacate and
        // skip block 2, then vacate block 1 instead.
        assert_eq!(pool.return_freed(4 * granule).unwrap(), block);
        pool.wait_release_idle();
        assert_eq!(tally.held(), absent + 2 * block);
        drop(detached_freed);
        assert_eq!(pool.return_freed(granule).unwrap(), block);
        pool.wait_release_idle();
        assert_eq!(tally.held(), absent + block);

        // Case 2: dropped store still pinned by a detached view in the newest block.
        let store2 = SlabStore::in_pool(&Charges::tally(&device), &pool, geometry, &[]).unwrap();
        store2.add_slabs(4, SlabFill::Zeroed).unwrap();
        assert_eq!(tally.held(), absent + 2 * block);
        // Free one slot in block 0 so block 3 (with 1 pinned granule) is
        // eligible to vacate into block 0.
        assert!(slabs.free_slab(2).unwrap());
        let detached_dropped = store2.slab_region(3, 0).unwrap().unwrap();
        drop(store2);
        // `store2` is gone from `pool.state().stores`, yet `detached_dropped`
        // still pins its granule in block 3: `vacate_emptiest` must unvacate
        // and skip block 3 cleanly instead of panicking, then vacate block 0
        // into block 3's 3 free granules.
        assert_eq!(pool.return_freed(4 * granule).unwrap(), block);
        pool.wait_release_idle();
        assert_eq!(tally.held(), absent + block);
        drop(detached_dropped);
    }

    /// `SlabStore::in_pool` rejects zero `slab_alignment` and zero
    /// `rows_per_slab` with `TensorError::SlabLayout` instead of panicking.
    #[test]
    fn slab_store_in_pool_rejects_zero_alignment_and_zero_rows_per_slab() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = Charges::tally(&device);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, 1 << 16, 1 << 18).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);

        let zero_align = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 16,
            capacity: 4,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: 0,
            regions: vec![(i32s, vec![2], 0)],
        };
        assert!(matches!(SlabStore::in_pool(&charges, &pool, zero_align, &[]), Err(TensorError::SlabLayout(_))));

        let zero_rows = SlabGeometry {
            rows_per_slab: 0,
            logical_rows: 16,
            capacity: 4,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        assert!(matches!(SlabStore::in_pool(&charges, &pool, zero_rows, &[]), Err(TensorError::SlabLayout(_))));
    }

    /// `Pool::return_freed_sync` waits for in-flight fences without spawning a
    /// redundant `await_owed` waiter and does not return until every returned
    /// block has physically dropped and `releasing()` is false.
    #[test]
    fn return_freed_sync_waits_for_in_flight_and_clears_releasing() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18);
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&Charges::tally(&device), &pool, geometry, &[]).unwrap();
        slabs.add_slabs(8, SlabFill::Zeroed).unwrap();

        let flight = Arc::new(Flight::default());
        pool.0.absent.allocation.record_device_use(DeviceQueue::Transfer(0), Arc::new(InFlight(flight.clone())), false);
        for slot in 4..8 {
            assert!(slabs.free_slab(slot).unwrap());
        }
        let completer = {
            let flight = flight.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(10));
                flight.complete();
            })
        };
        assert_eq!(pool.return_freed_sync(block).unwrap(), block);
        completer.join().unwrap();
        assert_eq!(tally.held(), absent + block, "block physically dropped before return_freed_sync returned");
        assert!(!pool.releasing(), "pool is not releasing after return_freed_sync");
        let immediate = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = immediate.clone();
        pool.wake_on_release(move || flag.store(true, Ordering::Release));
        assert!(immediate.load(Ordering::Acquire), "wake_on_release fires immediately after return_freed_sync");
    }

    /// `Slots::generation` advances on `add_slabs`, `free_slab`, and `adopt`
    /// while holding `slabs`, keeping `SlabView::reach()` in sync with the
    /// live slab table.
    #[test]
    fn generation_advances_on_add_free_and_adopt() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = Charges::tally(&device);
        let (granule, block) = (1 << 16, 1 << 18);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, granule, block).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[]).unwrap();
        let g0 = slabs.slots.generation();
        slabs.add_slabs(8, SlabFill::Zeroed).unwrap();
        let g1 = slabs.slots.generation();
        assert!(g1 > g0, "add_slabs bumps generation");

        for slot in [1, 4, 5, 6] {
            assert!(slabs.free_slab(slot).unwrap());
        }
        let g2 = slabs.slots.generation();
        assert!(g2 > g1, "free_slab bumps generation");

        assert_eq!(pool.return_freed(4 * granule).unwrap(), block);
        let g3 = slabs.slots.generation();
        assert!(g3 > g2, "adopt bumps generation");
    }

    /// `Slots::adopt` keeps `Slots::slabs` a leaf lock and never holds it
    /// across `moves::submit`: a concurrent `region_view` succeeds while
    /// `moves::submit` is blocked, keeps the old granule alive with intact
    /// bytes, and `vacate_emptiest` skips the block cleanly via
    /// `GranulePool::try_vacated` instead of panicking.
    #[test]
    fn adopt_releases_slabs_lock_across_moves_submit_and_skips_mid_adopt_view() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18); // 4 granules per block
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&crate::memory::Charges::tally(&device), &pool, geometry, &[]).unwrap();
        for _ in 0..8 {
            slabs.add_slab(SlabFill::Zeroed).unwrap();
        }
        assert_eq!(tally.held(), absent + 2 * block);
        let image = (0..8i32).flat_map(|value| (value + 11).to_le_bytes()).collect::<Vec<_>>();
        let old_address = {
            let view = slabs.slab_region(7, 0).unwrap().unwrap();
            view.write_from_host(&image).unwrap();
            view.device_address()
        };
        // Free 1 slot in block 0 and 3 slots in block 1 so vacating block 1
        // moves slot 7 into block 0. Pin slot 0 in block 0 so skipping block 1
        // does not vacate block 0 into block 1's 3 free slots.
        for slot in [1, 4, 5, 6] {
            assert!(slabs.free_slab(slot).unwrap());
        }
        let _pin_block0 = slabs.slab_region(0, 0).unwrap().unwrap();

        // Hold a host write permit on the pool's hazard domain so `moves::submit`
        // blocks inside `domain.acquire_for_device(true)` while holding
        // `slabs.slots.repointed`.
        let host_permit = pool.0.absent.allocation.acquire(true).unwrap();
        let pool_bg = pool.clone();
        let handle = std::thread::spawn(move || pool_bg.return_freed(4 * granule));

        // Wait until `Slots::adopt` enters Phase 2 (`repointed` locked, blocked
        // inside `moves::submit`).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while slabs.slots.repointed.try_lock().is_ok() {
            assert!(std::time::Instant::now() < deadline, "adopt did not reach moves::submit in time");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // `region_view` must succeed immediately while `moves::submit` is
        // blocked (would deadlock if `Slots::adopt` held `Slots::slabs`).
        let mid_view = slabs.slab_region(7, 0).unwrap().unwrap();
        assert_eq!(mid_view.device_address(), old_address, "mid-adopt view still sees the old granule");

        // Unblock `moves::submit` and let `return_freed` finish. Because
        // `mid_view` was created during Phase 2, `Slots::adopt` detects the
        // view increment in Phase 3 and leaves slot 7 at `old_address` without
        // repointing `self.table`, so any write through `mid_view` is preserved.
        drop(host_permit);
        assert_eq!(
            handle.join().unwrap().unwrap(),
            0,
            "block pinned by a mid-adopt view is skipped cleanly"
        );
        assert_eq!(tally.held(), absent + 2 * block, "pinned block stays held while mid_view lives");

        // Writing through `mid_view` after `adopt` finishes must be visible to
        // subsequent readers of slot 7 (previously lost because `adopt`
        // unconditionally repointed slot 7 to the stale copy).
        let updated = (0..8i32).flat_map(|value| (value + 99).to_le_bytes()).collect::<Vec<_>>();
        mid_view.write_from_host(&updated).unwrap();
        assert_eq!(mid_view.read_to_host().unwrap(), updated, "mid-adopt view reads updated bytes from old granule");

        let still_old = slabs.slab_region(7, 0).unwrap().unwrap();
        assert_eq!(still_old.device_address(), old_address, "slot 7 stayed on old granule while mid-adopt view was created");
        assert_eq!(still_old.read_to_host().unwrap(), updated, "slot 7 observes mid-adopt write with no data loss");
        drop(still_old);

        // Dropping the mid-adopt view allows the next `return_freed(0)` to
        // move slot 7 (carrying `updated`) to a new granule and return the
        // emptied block.
        drop(mid_view);
        assert_eq!(pool.return_freed(0).unwrap(), block, "emptied block returns once the mid-adopt view drops");
        pool.join_waiters();
        assert_eq!(tally.held(), absent + block);
        let moved_view = slabs.slab_region(7, 0).unwrap().unwrap();
        assert_ne!(moved_view.device_address(), old_address, "slot 7 moved to a new granule on the follow-up pass");
        assert_eq!(moved_view.read_to_host().unwrap(), updated, "moved slot preserves the updated bytes");
    }

    /// Even if a concurrent writer acquires a `region_view` during `Slots::adopt`
    /// Phase 2, writes new bytes, and drops the view BEFORE Phase 3 runs (so
    /// `Arc::strong_count` is back to 1), `Slab::views` detects the mid-adopt
    /// view and aborts moving that slot so the write is never overwritten by
    /// the stale Phase 2 copy.
    #[test]
    fn adopt_preserves_mid_adopt_write_even_after_view_drops() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18);
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&crate::memory::Charges::tally(&device), &pool, geometry, &[]).unwrap();
        for _ in 0..8 {
            slabs.add_slab(SlabFill::Zeroed).unwrap();
        }
        let old_image = (0..8i32).flat_map(|value| (value + 1).to_le_bytes()).collect::<Vec<_>>();
        let old_address = {
            let view = slabs.slab_region(7, 0).unwrap().unwrap();
            view.write_from_host(&old_image).unwrap();
            view.device_address()
        };
        for slot in [1, 4, 5, 6] {
            assert!(slabs.free_slab(slot).unwrap());
        }
        let _pin_block0 = slabs.slab_region(0, 0).unwrap().unwrap();

        let host_permit = pool.0.absent.allocation.acquire(true).unwrap();
        let pool_bg = pool.clone();
        let handle = std::thread::spawn(move || pool_bg.return_freed(4 * granule));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while slabs.slots.repointed.try_lock().is_ok() {
            assert!(std::time::Instant::now() < deadline, "adopt did not reach moves::submit in time");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // Acquire a view during Phase 2, then drop it BEFORE Phase 3 so
        // `strong_count` returns to 1; `Slab::views` must still catch it.
        let mid_view = slabs.slab_region(7, 0).unwrap().unwrap();
        assert_eq!(mid_view.device_address(), old_address);
        drop(mid_view);

        drop(host_permit);
        assert_eq!(handle.join().unwrap().unwrap(), 0, "transient mid-adopt view aborts moving slot 7");
        let after = slabs.slab_region(7, 0).unwrap().unwrap();
        assert_eq!(after.device_address(), old_address, "slot 7 was not repointed after transient mid-adopt view");
        drop(after);

        assert_eq!(pool.return_freed(0).unwrap(), block);
        pool.join_waiters();
        assert_eq!(tally.held(), absent + block);
    }

    /// `Slots::region_view` never queries, waits on, or drops a
    /// `DeviceCompletion` while holding `Slots::slabs` or inside a
    /// `NoBlockingAllocationGuard` (the Windows WDDM circular deadlock where
    /// `expert-residency` blocked inside `cuEventQuery`/`cuEventSynchronize`
    /// while holding `residency`, starving `expert-requests` from unparking
    /// the compute kernel). Waiting is deferred to `TensorInner::wait_adopted`
    /// outside that guard, and becomes a lock-free no-op once settled.
    #[test]
    fn region_view_never_blocks_or_queries_completion_inside_no_blocking_allocation_guard() {
        struct CountingCompletion {
            flight: Arc<Flight>,
            completed_calls: Arc<AtomicU64>,
            ended_calls: Arc<AtomicU64>,
        }

        impl DeviceCompletion for CountingCompletion {
            fn completed(&self) -> Result<bool, ExecutionError> {
                self.completed_calls.fetch_add(1, Ordering::AcqRel);
                Ok(*self.flight.done.lock().unwrap())
            }

            fn ended(&self) -> Result<(), ExecutionError> {
                self.ended_calls.fetch_add(1, Ordering::AcqRel);
                let mut done = self.flight.done.lock().unwrap();
                while !*done {
                    done = self.flight.ended.wait(done).unwrap();
                }
                Ok(())
            }
        }

        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = Charges::tally(&device);
        let (granule, block) = (1 << 16, 1 << 18);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, granule, block).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 16,
            capacity: 4,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[]).unwrap();
        slabs.add_slab(SlabFill::Zeroed).unwrap();

        let flight = Arc::new(Flight::default());
        let completed_calls = Arc::new(AtomicU64::new(0));
        let ended_calls = Arc::new(AtomicU64::new(0));
        let fence = Arc::new(AdoptFence::pending());
        fence.submitted(Some(Arc::new(CountingCompletion {
            flight: flight.clone(),
            completed_calls: completed_calls.clone(),
            ended_calls: ended_calls.clone(),
        })));
        {
            let mut guard = slabs.slots.slabs();
            let slab = guard.slots.get_mut(&0).unwrap();
            Arc::get_mut(&mut slab.hold).expect("unique slab hold").adopt = Some(fence);
        }

        // Inside `NoBlockingAllocationGuard`, `slab_region` and `is_backed`
        // must succeed immediately with zero driver/completion calls.
        let view = {
            let _no_alloc = seismic_memory::enter_no_blocking_allocation();
            assert!(slabs.is_backed(0));
            assert!(!slabs.is_backed(1));
            let view = slabs.slab_region(0, 0).unwrap().unwrap();
            assert!(!view.is_adopted(), "unsettled adopt fence must report !is_adopted without blocking");
            assert_eq!(completed_calls.load(Ordering::Acquire), 0, "region_view must never poll completion");
            assert_eq!(ended_calls.load(Ordering::Acquire), 0, "region_view must never wait on completion");
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = view.wait_adopted();
                }))
                .is_err(),
                "waiting on an unsettled adopt fence inside NoBlockingAllocationGuard must panic"
            );
            view
        };

        // Outside the guard, `wait_adopted` waits for the copy completion once.
        let completer = {
            let flight = flight.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(10));
                flight.complete();
            })
        };
        view.wait_adopted().unwrap();
        completer.join().unwrap();
        assert_eq!(ended_calls.load(Ordering::Acquire), 1);

        // Once settled, `is_adopted` is true and `wait_adopted` takes the
        // lock-free fast path even inside a `NoBlockingAllocationGuard`
        // without touching the completion.
        {
            let _no_alloc = seismic_memory::enter_no_blocking_allocation();
            assert!(view.is_adopted());
            view.wait_adopted().unwrap();
        }
        assert_eq!(ended_calls.load(Ordering::Acquire), 1);
    }

    /// `Pool::return_freed_sync` settles any `pending_adopts` before returning
    /// so subsequent `is_adopted()` / `wait_adopted()` inside a
    /// `NoBlockingAllocationGuard` succeed lock-free without touching the
    /// completion.
    #[test]
    fn return_freed_sync_settles_pending_adopt_fences_for_no_blocking_scope() {
        struct CountingCompletion {
            flight: Arc<Flight>,
            ended_calls: Arc<AtomicU64>,
        }

        impl DeviceCompletion for CountingCompletion {
            fn completed(&self) -> Result<bool, ExecutionError> {
                Ok(*self.flight.done.lock().unwrap())
            }

            fn ended(&self) -> Result<(), ExecutionError> {
                self.ended_calls.fetch_add(1, Ordering::AcqRel);
                let mut done = self.flight.done.lock().unwrap();
                while !*done {
                    done = self.flight.ended.wait(done).unwrap();
                }
                Ok(())
            }
        }

        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = Charges::tally(&device);
        let (granule, block) = (1 << 16, 1 << 18);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, granule, block).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 16,
            capacity: 4,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[]).unwrap();
        slabs.add_slab(SlabFill::Zeroed).unwrap();

        let flight = Arc::new(Flight::default());
        flight.complete();
        let ended_calls = Arc::new(AtomicU64::new(0));
        let fence = Arc::new(AdoptFence::pending());
        fence.submitted(Some(Arc::new(CountingCompletion {
            flight: flight.clone(),
            ended_calls: ended_calls.clone(),
        })));
        {
            let mut guard = slabs.slots.slabs();
            let slab = guard.slots.get_mut(&0).unwrap();
            Arc::get_mut(&mut slab.hold).expect("unique slab hold").adopt = Some(fence.clone());
        }
        pool.0.state().pending_adopts.push(fence);

        // Before `return_freed_sync`, `is_adopted` is false under the guard.
        {
            let _no_alloc = seismic_memory::enter_no_blocking_allocation();
            let view = slabs.slab_region(0, 0).unwrap().unwrap();
            assert!(!view.is_adopted());
        }

        // `return_freed_sync` settles pending adopts on its non-blocking-free thread.
        pool.return_freed_sync(0).unwrap();
        assert_eq!(ended_calls.load(Ordering::Acquire), 1);

        // Now both `is_adopted` and `wait_adopted` succeed inside the guard.
        {
            let _no_alloc = seismic_memory::enter_no_blocking_allocation();
            let view = slabs.slab_region(0, 0).unwrap().unwrap();
            assert!(view.is_adopted());
            view.wait_adopted().unwrap();
        }
        assert_eq!(ended_calls.load(Ordering::Acquire), 1);
    }

    /// While `Slots::adopt` Phase 4 is still submitting table repoints
    /// (`AdoptFence` in `Pending`), `region_view` returns immediately under
    /// `NoBlockingAllocationGuard`; `wait_adopted` blocks until submission
    /// completes or propagates rollback failure if Phase 4 fails.
    #[test]
    fn region_view_succeeds_while_adopt_fence_is_pending_and_wait_propagates_failure() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = Charges::tally(&device);
        let (granule, block) = (1 << 16, 1 << 18);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, granule, block).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 16,
            capacity: 4,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[]).unwrap();
        slabs.add_slabs(2, SlabFill::Zeroed).unwrap();

        let fence_ok = Arc::new(AdoptFence::pending());
        let fence_err = Arc::new(AdoptFence::pending());
        {
            let mut guard = slabs.slots.slabs();
            Arc::get_mut(&mut guard.slots.get_mut(&0).unwrap().hold).expect("unique slab hold").adopt = Some(fence_ok.clone());
            Arc::get_mut(&mut guard.slots.get_mut(&1).unwrap().hold).expect("unique slab hold").adopt = Some(fence_err.clone());
        }

        let (view0, view1) = {
            let _no_alloc = seismic_memory::enter_no_blocking_allocation();
            (slabs.slab_region(0, 0).unwrap().unwrap(), slabs.slab_region(1, 0).unwrap().unwrap())
        };

        let finisher = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            fence_ok.submitted(None);
            fence_err.failed("simulated repoint failure".into());
        });

        view0.wait_adopted().unwrap();
        let err = view1.wait_adopted().unwrap_err();
        finisher.join().unwrap();
        assert!(
            matches!(err, ExecutionError::SubmissionFailed(ref msg) if msg.contains("simulated repoint failure")),
            "expected SubmissionFailed with rollback reason, got {err:?}"
        );
    }

    #[test]
    fn backed_set_tracks_add_free_and_sparse_slots() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18);
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally)));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 1024,
            capacity: 256,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&crate::memory::Charges::tally(&device), &pool, geometry, &[]).unwrap();
        assert_eq!(slabs.backed(), Vec::<usize>::new());
        assert_eq!(slabs.backed_count(), 0);

        let added = slabs.add_slabs_from(1, 3, SlabFill::Zeroed).unwrap();
        assert_eq!(added, vec![1, 2, 3]);
        assert_eq!(slabs.backed(), vec![1, 2, 3]);
        assert_eq!(slabs.backed_count(), 3);

        assert!(slabs.free_slab(2).unwrap());
        assert!(!slabs.free_slab(2).unwrap());
        assert_eq!(slabs.backed(), vec![1, 3]);
        assert_eq!(slabs.backed_count(), 2);

        let slot0 = slabs.add_slab(SlabFill::Zeroed).unwrap();
        assert_eq!(slot0, 0);
        assert_eq!(slabs.backed(), vec![0, 1, 3]);
        assert_eq!(slabs.backed_count(), 3);
    }

    #[test]
    fn wait_adopted_tensors_blocks_until_stalled_adopt_fence_settles_for_transfer_kernels() {
        struct CountingCompletion {
            flight: Arc<Flight>,
            completed_calls: Arc<AtomicU64>,
            ended_calls: Arc<AtomicU64>,
        }

        impl DeviceCompletion for CountingCompletion {
            fn completed(&self) -> Result<bool, ExecutionError> {
                self.completed_calls.fetch_add(1, Ordering::AcqRel);
                Ok(*self.flight.done.lock().unwrap())
            }

            fn ended(&self) -> Result<(), ExecutionError> {
                self.ended_calls.fetch_add(1, Ordering::AcqRel);
                let mut done = self.flight.done.lock().unwrap();
                while !*done {
                    done = self.flight.ended.wait(done).unwrap();
                }
                Ok(())
            }
        }

        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = Charges::tally(&device);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, 1 << 16, 1 << 18).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 16,
            capacity: 4,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[]).unwrap();
        slabs.add_slab(SlabFill::Zeroed).unwrap();
        slabs.add_slab(SlabFill::Zeroed).unwrap();

        let flight = Arc::new(Flight::default());
        let completed_calls = Arc::new(AtomicU64::new(0));
        let ended_calls = Arc::new(AtomicU64::new(0));
        let fence = Arc::new(AdoptFence::pending());
        fence.submitted(Some(Arc::new(CountingCompletion {
            flight: flight.clone(),
            completed_calls: completed_calls.clone(),
            ended_calls: ended_calls.clone(),
        })));
        {
            let mut guard = slabs.slots.slabs();
            let slab = guard.slots.get_mut(&1).unwrap();
            Arc::get_mut(&mut slab.hold).expect("unique slab hold").adopt = Some(fence);
        }

        let input_view = Arc::new(slabs.slab_region(0, 0).unwrap().unwrap());
        let output_view = Arc::new(slabs.slab_region(1, 0).unwrap().unwrap());
        assert!(input_view.is_adopted());
        assert!(!output_view.is_adopted());

        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let handle = std::thread::spawn(move || {
            crate::native::transfer::TransferInner::wait_adopted_tensors([&input_view, &output_view])
                .expect("wait_adopted_tensors succeeds once adoption finishes");
            done_bg.store(true, Ordering::Release);
        });

        // While adoption is stalled, transfer-kernel pre-issue wait MUST block
        // even though all public caller waits are satisfied.
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(
            !done.load(Ordering::Acquire),
            "transfer kernel must wait on stalled AdoptFence before issue"
        );

        flight.complete();
        handle.join().expect("waiter thread joins cleanly");
        assert!(done.load(Ordering::Acquire));
        assert!(ended_calls.load(Ordering::Acquire) >= 1);
    }

    #[test]
    fn permute_slots_zero_copy_swaps_pool_backed_cycles_and_chains() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = Charges::tally(&device);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, 1 << 16, 1 << 18).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let lent0 = Arc::new(
            TensorInner::zeros(&charges, i32s, &[8, 2]).unwrap(),
        );
        let lent1 = Arc::new(
            TensorInner::zeros(&charges, i32s, &[8, 2]).unwrap(),
        );
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: 2 * BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0), (i32s, vec![2], BLOCK_ALIGNMENT)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[lent0, lent1]).unwrap();
        let added = slabs.add_slabs(6, SlabFill::Zeroed).unwrap();
        assert_eq!(added, vec![2, 3, 4, 5, 6, 7]);

        // Tag every slot's two regions with unique byte patterns.
        let write_tag = |slot: usize, tag: i32| {
            for region in 0..2 {
                let view = slabs.slab_region(slot, region).unwrap().unwrap();
                let vals: Vec<i32> = (0..8).map(|i| tag * 100 + (region as i32) * 10 + i).collect();
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                view.write_from_host(&bytes).unwrap();
            }
        };
        let read_tag = |slot: usize, region: usize| -> Vec<i32> {
            let view = slabs.slab_region(slot, region).unwrap().unwrap();
            let bytes = view.read_to_host().unwrap();
            bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        for slot in 0..8 {
            write_tag(slot, (slot as i32) + 1);
        }

        // Snapshot physical granule IDs before permutation to prove zero-copy swap.
        let granule_of = |slot: usize| -> GranuleId {
            slabs.slots.slabs().slots.get(&slot).unwrap().granule().unwrap()
        };
        let (g2, g3, g4, g6) = (granule_of(2), granule_of(3), granule_of(4), granule_of(6));

        // Permute pure >= lent cycle (2 -> 4 -> 6 -> 2) and open chain (3 -> 5).
        slabs
            .permute_slots(&[(2, 4), (4, 6), (6, 2), (3, 5)], None, &charges)
            .unwrap();

        // Granules moved in O(1) without copying bytes, and pool holder records match.
        assert_eq!(granule_of(4), g2);
        assert_eq!(granule_of(6), g4);
        assert_eq!(granule_of(2), g6);
        assert_eq!(granule_of(5), g3);
        {
            let state = pool.0.state();
            assert_eq!(state.granules.holder(g2).unwrap().slot, 4);
            assert_eq!(state.granules.holder(g4).unwrap().slot, 6);
            assert_eq!(state.granules.holder(g6).unwrap().slot, 2);
            assert_eq!(state.granules.holder(g3).unwrap().slot, 5);
        }
        // Data at every destination slot matches original source tag across both regions.
        for &(dst, orig_tag) in &[(4, 3), (6, 5), (2, 7), (5, 4), (0, 1), (1, 2), (7, 8)] {
            for region in 0..2 {
                let expected: Vec<i32> = (0..8).map(|i| orig_tag * 100 + (region as i32) * 10 + i).collect();
                assert_eq!(read_tag(dst, region), expected, "slot {dst} region {region}");
            }
        }
    }

    #[test]
    fn permute_slots_point_many_error_leaves_pool_and_slabs_untouched() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = Charges::tally(&device);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, 1 << 16, 1 << 18).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let lent0 = Arc::new(TensorInner::zeros(&charges, i32s, &[8, 2]).unwrap());
        let lent1 = Arc::new(TensorInner::zeros(&charges, i32s, &[8, 2]).unwrap());
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: 2 * BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0), (i32s, vec![2], BLOCK_ALIGNMENT)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[lent0, lent1]).unwrap();
        slabs.add_slabs(6, SlabFill::Zeroed).unwrap();

        let write_tag = |slot: usize, tag: i32| {
            for region in 0..2 {
                let view = slabs.slab_region(slot, region).unwrap().unwrap();
                let vals: Vec<i32> = (0..8).map(|i| tag * 100 + (region as i32) * 10 + i).collect();
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                view.write_from_host(&bytes).unwrap();
            }
        };
        let read_tag = |slot: usize, region: usize| -> Vec<i32> {
            let view = slabs.slab_region(slot, region).unwrap().unwrap();
            let bytes = view.read_to_host().unwrap();
            bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        for slot in 2..8 {
            write_tag(slot, (slot as i32) + 1);
        }

        let granule_of = |slot: usize| -> GranuleId {
            slabs.slots.slabs().slots.get(&slot).unwrap().granule().unwrap()
        };
        let (g2, g4, g6) = (granule_of(2), granule_of(4), granule_of(6));
        let gen_before = slabs.slots.generation.load(Ordering::Acquire);

        // Inject a `point_many` failure during Phase 1 pointer-cycle rotation.
        *slabs.slots.inject_point_error.lock().unwrap() =
            Some(ExecutionError::SubmissionFailed("injected point_many failure".into()));
        let err = slabs.permute_slots(&[(2, 4), (4, 6), (6, 2)], None, &charges);
        assert!(err.is_err(), "injected point_many error must surface");
        *slabs.slots.inject_point_error.lock().unwrap() = None;

        // `slabs`, `pool` granule holders, `generation`, and data must be untouched.
        assert_eq!(slabs.slots.generation.load(Ordering::Acquire), gen_before);
        assert_eq!(granule_of(2), g2);
        assert_eq!(granule_of(4), g4);
        assert_eq!(granule_of(6), g6);
        {
            let state = pool.0.state();
            assert_eq!(state.granules.holder(g2).unwrap().slot, 2);
            assert_eq!(state.granules.holder(g4).unwrap().slot, 4);
            assert_eq!(state.granules.holder(g6).unwrap().slot, 6);
        }
        for slot in [2usize, 4, 6] {
            for region in 0..2 {
                let expected: Vec<i32> = (0..8).map(|i| ((slot as i32) + 1) * 100 + (region as i32) * 10 + i).collect();
                assert_eq!(read_tag(slot, region), expected);
            }
        }

        // Once the transient error clears, retrying the exact same permutation succeeds cleanly.
        slabs.permute_slots(&[(2, 4), (4, 6), (6, 2)], None, &charges).unwrap();
        assert_eq!(granule_of(4), g2);
        assert_eq!(granule_of(6), g4);
        assert_eq!(granule_of(2), g6);
    }

    #[test]
    fn permute_slots_copies_cycles_and_chains_touching_lent() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = Charges::tally(&device);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, 1 << 16, 1 << 18).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let lent0 = Arc::new(TensorInner::zeros(&charges, i32s, &[8, 2]).unwrap());
        let lent1 = Arc::new(TensorInner::zeros(&charges, i32s, &[8, 2]).unwrap());
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 24,
            capacity: 6,
            slab_bytes: 2 * BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0), (i32s, vec![2], BLOCK_ALIGNMENT)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[lent0, lent1]).unwrap();
        assert_eq!(slabs.add_slabs(4, SlabFill::Zeroed).unwrap(), vec![2, 3, 4, 5]);

        let write_tag = |slot: usize, tag: i32| {
            for region in 0..2 {
                let view = slabs.slab_region(slot, region).unwrap().unwrap();
                let vals: Vec<i32> = (0..8).map(|i| tag * 100 + (region as i32) * 10 + i).collect();
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                view.write_from_host(&bytes).unwrap();
            }
        };
        let read_tag = |slot: usize, region: usize| -> Vec<i32> {
            let view = slabs.slab_region(slot, region).unwrap().unwrap();
            let bytes = view.read_to_host().unwrap();
            bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        for slot in 0..6 {
            write_tag(slot, (slot as i32) + 10);
        }

        // Case 1: closed cycle touching lent (0 -> 3 -> 1 -> 0) using free scratch_slot = Some(5).
        slabs
            .permute_slots(&[(0, 3), (3, 1), (1, 0)], Some(5), &charges)
            .unwrap();
        for &(dst, orig_tag) in &[(3, 10), (1, 13), (0, 11), (2, 12), (4, 14)] {
            for region in 0..2 {
                let expected: Vec<i32> = (0..8).map(|i| orig_tag * 100 + (region as i32) * 10 + i).collect();
                assert_eq!(read_tag(dst, region), expected, "case1 slot {dst} region {region}");
            }
        }

        // Case 2: closed cycle touching lent (0 -> 2 -> 1 -> 0) with NO scratch_slot (transient alloc).
        slabs
            .permute_slots(&[(0, 2), (2, 1), (1, 0)], None, &charges)
            .unwrap();
        for &(dst, orig_tag) in &[(2, 11), (1, 12), (0, 13), (3, 10), (4, 14)] {
            for region in 0..2 {
                let expected: Vec<i32> = (0..8).map(|i| orig_tag * 100 + (region as i32) * 10 + i).collect();
                assert_eq!(read_tag(dst, region), expected, "case2 slot {dst} region {region}");
            }
        }

        // Case 3: open chain touching lent (0 -> 1 -> 5).
        slabs
            .permute_slots(&[(0, 1), (1, 5)], None, &charges)
            .unwrap();
        for &(dst, orig_tag) in &[(1, 13), (5, 12), (2, 11), (3, 10), (4, 14)] {
            for region in 0..2 {
                let expected: Vec<i32> = (0..8).map(|i| orig_tag * 100 + (region as i32) * 10 + i).collect();
                assert_eq!(read_tag(dst, region), expected, "case3 slot {dst} region {region}");
            }
        }
    }

    #[test]
    fn permute_slots_until_preempts_cleanly_at_every_step_and_resumes_to_target() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = Charges::tally(&device);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, 1 << 16, 1 << 19).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let lent0 = Arc::new(TensorInner::zeros(&charges, i32s, &[8, 2]).unwrap());
        let lent1 = Arc::new(TensorInner::zeros(&charges, i32s, &[8, 2]).unwrap());
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 36,
            capacity: 9,
            slab_bytes: 2 * BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0), (i32s, vec![2], BLOCK_ALIGNMENT)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[lent0, lent1]).unwrap();
        assert_eq!(slabs.add_slabs(7, SlabFill::Zeroed).unwrap(), vec![2, 3, 4, 5, 6, 7, 8]);

        let write_tag = |slot: usize, tag: i32| {
            for region in 0..2 {
                let view = slabs.slab_region(slot, region).unwrap().unwrap();
                let vals: Vec<i32> = (0..8).map(|i| tag * 100 + (region as i32) * 10 + i).collect();
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                view.write_from_host(&bytes).unwrap();
            }
        };
        let read_tag = |slot: usize, region: usize| -> Vec<i32> {
            let view = slabs.slab_region(slot, region).unwrap().unwrap();
            let bytes = view.read_to_host().unwrap();
            bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
        };

        // Pre-set stop returns immediately with zero moves and untouched slots.
        for slot in 0..9 {
            write_tag(slot, (slot as i32) + 1);
        }
        let stopped = AtomicBool::new(true);
        let done = slabs
            .permute_slots_until(&[(0, 3), (3, 1), (1, 0)], Some(8), &charges, &stopped)
            .unwrap();
        assert!(done.is_empty());
        for slot in 0..9 {
            let expected: Vec<i32> = (0..8).map(|i| ((slot as i32) + 1) * 100 + i).collect();
            assert_eq!(read_tag(slot, 0), expected);
        }

        // Test stopping after every poll count `stop_after` across a mixed plan:
        // - pure `>= lent` pointer cycle: 5 -> 6 -> 5
        // - `< lent` open chain: 1 -> 2 -> 7 (7 free)
        // - `< lent` closed cycle: 0 -> 3 -> 4 -> 0 (with scratch_slot = Some(8) and None)
        for use_free_scratch in [true, false] {
            for stop_after in 0..=10usize {
                // Logical occupancy: `occupant[slot] = Some((item_id, home_slot))`.
                let mut occupant: Vec<Option<(i32, usize)>> = vec![None; 9];
                let initial: &[(usize, i32, usize)] = &[
                    (0, 10, 3),
                    (3, 11, 4),
                    (4, 12, 0),
                    (1, 13, 2),
                    (2, 14, 7),
                    (5, 15, 6),
                    (6, 16, 5),
                ];
                for &(slot, id, home) in initial {
                    occupant[slot] = Some((id, home));
                    write_tag(slot, id);
                }
                // Resume in passes until every item is at its home slot.
                let mut saw_partial = false;
                for pass in 0..16 {
                    let moves: Vec<(usize, usize)> = occupant
                        .iter()
                        .enumerate()
                        .filter_map(|(slot, item)| item.and_then(|(_, home)| (slot != home).then_some((slot, home))))
                        .collect();
                    if moves.is_empty() {
                        break;
                    }
                    let used: BTreeSet<usize> = moves.iter().flat_map(|&(a, b)| [a, b]).collect();
                    let scratch = use_free_scratch
                        .then(|| (0..9).find(|s| occupant[*s].is_none() && !used.contains(s)))
                        .flatten();
                    let mut polls = 0usize;
                    let completed = slabs
                        .permute_slots_with_stop(&moves, scratch, &charges, || {
                            let hit = pass == 0 && polls >= stop_after;
                            polls += 1;
                            hit
                        })
                        .unwrap();
                    if pass == 0 && completed.len() < moves.len() {
                        saw_partial = true;
                    }
                    // Apply `completed` atomically (two-pass, identical to `Directory::rehome_group`).
                    let mut extracted: Vec<((i32, usize), usize)> = Vec::with_capacity(completed.len());
                    for &(from, to) in &completed {
                        let item = occupant[from].take().expect("completed source must be occupied");
                        extracted.push((item, to));
                    }
                    for (item, to) in extracted {
                        assert!(occupant[to].is_none(), "completed destination {to} must be free");
                        occupant[to] = Some(item);
                    }
                    // Every occupied slot's physical bytes MUST match its logical occupant after EVERY pass!
                    for (slot, item) in occupant.iter().enumerate() {
                        if let Some((id, _)) = item {
                            for region in 0..2 {
                                let expected: Vec<i32> = (0..8).map(|i| id * 100 + (region as i32) * 10 + i).collect();
                                assert_eq!(
                                    read_tag(slot, region),
                                    expected,
                                    "use_free_scratch={use_free_scratch} stop_after={stop_after} pass={pass} slot={slot} region={region}"
                                );
                            }
                        }
                    }
                }
                if stop_after == 2 {
                    assert!(saw_partial, "use_free_scratch={use_free_scratch} should observe partial preemption");
                }
                // Final state: every item is at its exact home slot with intact bytes.
                for &(_, id, home) in initial {
                    assert_eq!(occupant[home], Some((id, home)));
                    for region in 0..2 {
                        let expected: Vec<i32> = (0..8).map(|i| id * 100 + (region as i32) * 10 + i).collect();
                        assert_eq!(read_tag(home, region), expected);
                    }
                }
            }
        }
    }

    /// Issue #529 regression: when `point_many` fails with `DeviceRefused`
    /// (such as Windows WDDM Vulkan `vkQueueSubmit2` returning
    /// `ERROR_OUT_OF_DEVICE_MEMORY` with `required: 0` during cleanup/shrink),
    /// `free_slab` / `free_slabs` must defer the absent-table repoint instead
    /// of failing and trapping granules. Granules and empty blocks return
    /// immediately to relieve pressure, subsequent compute flushes block until
    /// pressure clears, and once cleared the device table is repaired to
    /// `pool.absent`.
    #[test]
    fn free_slabs_defers_absent_repoint_on_device_refused_and_releases_granules_and_blocks() {
        use seismic_compiler::errors::RefusalReading;
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18); // 4 granules per block
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent_bytes = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 8 * 4,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&crate::memory::Charges::tally(&device), &pool, geometry, &[]).unwrap();
        assert_eq!(slabs.add_slabs(4, SlabFill::Unwritten).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(tally.held(), absent_bytes + block);
        assert_eq!(slabs.backed_count(), 4);

        let refusal = ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::HeapBudget {
                budget: 17_911_598_592,
                usage: 15_427_570_728,
            },
        };
        *slabs.slots.inject_point_error.lock().unwrap() = Some(refusal.clone());

        // Single-slot free (as in expert-bank rollback) and batched free both
        // succeed under `DeviceRefused`, immediately freeing granules.
        assert!(slabs.free_slab(3).unwrap());
        assert_eq!(slabs.backed_count(), 3);
        assert_eq!(slabs.free_slabs(&[0, 1, 2, 2]).unwrap(), 3);
        assert_eq!(slabs.backed_count(), 0);
        assert_eq!(pool.free_granules(), 4);
        assert!(slabs.slots.has_pending_absent());
        assert!(device.pending_slab_repairs.has_pending());

        // Empty block returns to the tally immediately even while `DeviceRefused` persists.
        assert_eq!(pool.return_freed_sync(block).unwrap(), block);
        assert_eq!(tally.held(), absent_bytes, "empty block returned despite ongoing DeviceRefused");

        // While `DeviceRefused` persists, flushing before a compute submission
        // or table read fails cleanly rather than exposing stale entries.
        assert!(matches!(
            device.pending_slab_repairs.flush(),
            Err(ExecutionError::DeviceRefused { required: 0, .. })
        ));
        assert!(slabs.table(0).is_err());
        assert!(slabs.slots.has_pending_absent());
        assert!(device.pending_slab_repairs.has_pending());

        // Once pressure clears, flush repairs every freed slot's table entry to `pool.absent`.
        *slabs.slots.inject_point_error.lock().unwrap() = None;
        device.pending_slab_repairs.flush().unwrap();
        assert!(!slabs.slots.has_pending_absent());
        assert!(!device.pending_slab_repairs.has_pending());

        let table = slabs.table(0).unwrap().read_to_host().unwrap();
        for slot in 0..4 {
            let word = u64::from_le_bytes(table[slot * 8..(slot + 1) * 8].try_into().unwrap());
            assert_eq!(word, slabs.slots.absent, "slot {slot} repaired to pool.absent");
        }
    }

    /// Deferred absent repoints are piggybacked onto the next `add_slabs`
    /// (`point_many`), clearing reclaimed slots with their new granule address
    /// and remaining unbacked dirty slots with `pool.absent`.
    #[test]
    fn free_slabs_piggybacks_deferred_absent_repoints_on_add_slabs_and_reclaim() {
        use seismic_compiler::errors::RefusalReading;
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = crate::memory::Charges::tally(&device);
        let (granule, block) = (1 << 16, 1 << 18);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, granule, block).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 4 * 4,
            capacity: 4,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[]).unwrap();
        assert_eq!(slabs.add_slabs(4, SlabFill::Unwritten).unwrap(), vec![0, 1, 2, 3]);

        // Defer absent repoints for slots 1 and 2 while `DeviceRefused` is active.
        *slabs.slots.inject_point_error.lock().unwrap() = Some(ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::Host,
        });
        assert_eq!(slabs.free_slabs(&[1, 2]).unwrap(), 2);
        assert!(slabs.slots.has_pending_absent());

        // Clear pressure and reclaim slot 1 via `add_slabs`: slot 1 receives its
        // new granule address and slot 2 is piggybacked to `pool.absent`.
        *slabs.slots.inject_point_error.lock().unwrap() = None;
        assert_eq!(slabs.add_slabs(1, SlabFill::Unwritten).unwrap(), vec![1]);
        assert!(!slabs.slots.has_pending_absent());
        device.pending_slab_repairs.flush().unwrap();
        assert!(!device.pending_slab_repairs.has_pending());

        let table = slabs.table(0).unwrap().read_to_host().unwrap();
        let slot1 = u64::from_le_bytes(table[8..16].try_into().unwrap());
        let slot2 = u64::from_le_bytes(table[16..24].try_into().unwrap());
        assert_ne!(slot1, slabs.slots.absent, "reclaimed slot 1 points to its new granule");
        assert_eq!(slot2, slabs.slots.absent, "still-free slot 2 was piggybacked to pool.absent");
    }

    /// `free_slabs` rejects any batch containing a lent slot with `SlabLayout`
    /// before mutating or freeing any other slot in the batch.
    #[test]
    fn free_slabs_rejects_lent_slot_without_mutating_store() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let charges = crate::memory::Charges::tally(&device);
        let (granule, block) = (1 << 16, 1 << 18);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, granule, block).unwrap();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let lent = Arc::new(TensorInner::zeros(&charges, i32s, &[4, 2]).unwrap());
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 4 * 4,
            capacity: 4,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[lent]).unwrap();
        assert_eq!(slabs.add_slabs(2, SlabFill::Unwritten).unwrap(), vec![1, 2]);
        let err = slabs.free_slabs(&[2, 0]).expect_err("lent slot 0 must be refused");
        assert!(matches!(err, TensorError::SlabLayout(_)), "expected SlabLayout, got {err}");
        assert_eq!(slabs.backed(), vec![0, 1, 2], "slot 2 must not be mutated when batch contains a lent slot");
    }

    /// Live discrete Vulkan test reproducing Issue #529: on a `DeviceOnly`
    /// Vulkan pool whose slab address table is not host-addressed, batched
    /// `free_slabs` submits one device repoint in the healthy path, and under
    /// `DeviceRefused { required: 0, HeapBudget }` defers absent repoints,
    /// releases empty blocks immediately, and repairs the GPU table on flush.
    #[cfg(not(target_os = "macos"))]
    #[test]
    #[ignore = "requires a Vulkan host"]
    fn vulkan_free_slabs_under_device_refused_releases_blocks_and_repairs_table() {
        use seismic_compiler::errors::RefusalReading;
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog
            .topology()
            .executors()
            .iter()
            .find(|e| e.backend() == seismic_lang::registry::BackendName::Vulkan)
            .expect("Vulkan device required")
            .id();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18); // 4 granules per block
        let pool_charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let charges = crate::memory::Charges::tally(&device);
        let pool = Pool::open(&pool_charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent_bytes = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 256 * 4,
            capacity: 256,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[]).unwrap();
        assert!(
            slabs.slots.table.storage().host_address().is_none(),
            "discrete Vulkan DeviceOnly slab table uses device repoints"
        );

        // Claim 232 slots (58 blocks), then test healthy batched `free_slabs`
        // uses a single `moves::submit` device repoint for multiple slots.
        let added = slabs.add_slabs(232, SlabFill::Unwritten).unwrap();
        assert_eq!(added.len(), 232);
        let repoints_before = slabs.device_repoints();
        assert_eq!(slabs.free_slabs(&[229, 230, 231]).unwrap(), 3);
        assert_eq!(
            slabs.device_repoints(),
            repoints_before + 1,
            "batched free_slabs issues a single Vulkan table repoint submission"
        );

        // Now inject the exact Issue #529 `DeviceRefused { required: 0, HeapBudget }`
        // and free record 228 (and the remaining slots of block 57: 228..232 are now all free).
        *slabs.slots.inject_point_error.lock().unwrap() = Some(ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::HeapBudget {
                budget: 17_911_598_592,
                usage: 15_427_570_728,
            },
        });
        assert!(slabs.free_slab(228).unwrap(), "free_slab(228) must succeed under DeviceRefused");
        assert_eq!(slabs.backed_count(), 228);
        assert!(slabs.slots.has_pending_absent());
        assert!(device.pending_slab_repairs.has_pending());

        // Block 57 (holding slots 228..232) is now empty and returns cleanly despite DeviceRefused.
        // Vulkan rounds each block allocation up to at least the device's minimum
        // memory object size, so the returned held bytes are `>= block`.
        let held_before_return = tally.held();
        let returned = pool.return_freed_sync(block).unwrap();
        assert!(returned >= block, "expected at least one block ({block} B) returned, got {returned}");
        assert_eq!(tally.held(), held_before_return - returned);
        assert!(tally.held() > absent_bytes);

        // Clear pressure and flush repairs to Vulkan VRAM, verifying slot 228 points to pool.absent.
        *slabs.slots.inject_point_error.lock().unwrap() = None;
        let repoints_before_flush = slabs.device_repoints();
        device.pending_slab_repairs.flush().unwrap();
        assert_eq!(slabs.device_repoints(), repoints_before_flush + 1);
        assert!(!slabs.slots.has_pending_absent());
        assert!(!device.pending_slab_repairs.has_pending());

        let table = slabs.table(0).unwrap().read_to_host().unwrap();
        let word_228 = u64::from_le_bytes(table[228 * 8..229 * 8].try_into().unwrap());
        assert_eq!(word_228, slabs.slots.absent, "Vulkan table entry 228 repaired to pool.absent");
    }

    /// Regression for #634: when `Slots::adopt` Phase 2 (`MoveStep::Copy`,
    /// `cuMemcpyDtoDAsync` on CUDA) fails with `ExecutionError::DeviceRefused`
    /// under WDDM/VRAM OOM during `Pool::return_freed_sync`, `return_freed_sync`
    /// must keep any already-empty blocks returned, defer block vacation, and
    /// return `Ok(returned)` rather than erroring and panicking ledger reclaim.
    /// Once pressure clears, the next `return_freed_sync(0)` completes vacation
    /// and returns the remaining owed block cleanly.
    #[test]
    fn return_freed_sync_defers_vacate_on_copy_device_refused_and_recovers() {
        use seismic_compiler::errors::RefusalReading;
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let topology = catalog.topology();
        let id = topology
            .executors()
            .iter()
            .find(|e| e.backend() == seismic_lang::registry::BackendName::Cuda)
            .or_else(|| {
                topology
                    .executors()
                    .iter()
                    .find(|e| e.backend() == seismic_lang::registry::BackendName::Cpu)
            })
            .expect("CUDA or CPU device required")
            .id();
        let device = catalog.open(id).unwrap();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let block = (1u64 << 18).max(Pool::native_allocations(&device).granularity.next_multiple_of(4 * BLOCK_ALIGNMENT));
        let granule = block / 4; // 4 granules per block
        let pool_charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let charges = crate::memory::Charges::tally(&device);
        let pool = Pool::open(&pool_charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent_bytes = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 12 * 4,
            capacity: 12,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[]).unwrap();

        // Allocate 3 blocks (slots 0..12):
        // - Block 0 (slots 0..4): free slots 2, 3 -> 2 live, 2 free (target for vacation)
        // - Block 1 (slots 4..8): free slots 5, 6, 7 -> 1 live (emptiest -> requires copy to vacate!)
        // - Block 2 (slots 8..12): free all 4 slots 8..12 -> completely empty (returns without copy!)
        assert_eq!(slabs.add_slabs(12, SlabFill::Unwritten).unwrap().len(), 12);
        let held_after_alloc = tally.held();
        assert!(held_after_alloc >= absent_bytes + 3 * block);
        let block_held = (held_after_alloc - absent_bytes) / 3;
        assert_eq!(held_after_alloc, absent_bytes + 3 * block_held);
        assert_eq!(slabs.free_slabs(&[2, 3, 5, 6, 7, 8, 9, 10, 11]).unwrap(), 9);

        // Inject CUDA `device copy` OOM (`DeviceRefused { required: 0, DeviceFree }`):
        // Block 2 (empty) must return immediately without copying, while vacating
        // Block 1 (which needs a copy) must defer cleanly with `Ok(block_held)`.
        *slabs.slots.inject_point_error.lock().unwrap() = Some(ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::DeviceFree { free: 0, total: 32 << 30 },
        });
        let returned = pool
            .return_freed_sync(2 * block_held)
            .expect("return_freed_sync must defer vacation on copy DeviceRefused instead of erroring");
        assert_eq!(returned, block_held, "empty block must return even while vacation copy hits DeviceRefused");
        assert_eq!(tally.held(), absent_bytes + 2 * block_held);
        assert!(pool.owed() >= block_held, "remaining owed bytes stay queued for later drain");

        // Clear OOM pressure and drain owed bytes: Block 1 now vacates into Block 0
        // and drops cleanly, leaving only Block 0 + absent granule.
        *slabs.slots.inject_point_error.lock().unwrap() = None;
        let drained = pool
            .return_freed_sync(0)
            .expect("return_freed_sync(0) must vacate deferred block once pressure clears");
        assert_eq!(drained, block_held);
        assert_eq!(tally.held(), absent_bytes + block_held);
    }

    /// Regression for #527: on Vulkan, a pool shrink (`Pool::return_freed`)
    /// that runs while a host-gated compute submission is parked in
    /// `vulkan::Queue::waiting` MUST NOT enqueue `Slots::adopt` compaction
    /// behind that parked gate. Otherwise, a gate-answering thread (such as
    /// `expert-compute` running `LandedRecord::convert` -> `Records::hold` ->
    /// `wait_adopted()` to publish `FILE_ANSWER`, or `SiteRecords::weights`)
    /// deadlocks waiting for the held compaction copy behind the very host
    /// gate it must open.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn vulkan_return_freed_while_host_gated_never_deadlocks_wait_adopted() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let topology = catalog.topology();
        let Some(id) = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic_lang::registry::BackendName::Vulkan)
            .map(|executor| executor.id())
        else {
            return;
        };
        let Ok(device) = catalog.open(id) else {
            return;
        };
        let vk_device = match &device.kind {
            crate::backends::OpenedKind::Vulkan(opened) => opened.service().clone(),
            _ => unreachable!("selected Vulkan executor"),
        };
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::Shared).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18); // 4 granules per block
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::Shared, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::Shared, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&Charges::tally(&device), &pool, geometry, &[]).unwrap();
        slabs.add_slabs(8, SlabFill::Zeroed).unwrap();
        // Vulkan rounds each block allocation up to at least the device's
        // minimum memory object size, so each pool block may charge >= `block`.
        let held_two_blocks = tally.held();
        assert!(
            held_two_blocks >= absent + 2 * block,
            "expected at least two blocks ({} B) above absent ({absent} B), got {held_two_blocks}",
            2 * block
        );
        let one_block_held = (held_two_blocks - absent) / 2;

        let image: Vec<u8> = (0..8i32).flat_map(|v| (v + 42).to_le_bytes()).collect();
        {
            let view = slabs.slab_region(7, 0).unwrap().unwrap();
            view.write_from_host(&image).unwrap();
        }
        // Free 1 slot in block 0 and 3 slots in block 1 so vacating block 1
        // wants to relocate slot 7 into block 0 via `Slots::adopt`.
        for slot in [1, 4, 5, 6] {
            assert!(slabs.free_slab(slot).unwrap());
        }

        // Park a host-gated compute submission on Vulkan (mirrors DecodeBack
        // parked on `HostTimeline<Gate>` waiting for `FILE_ANSWER`).
        let gate = seismic_vulkan::direct::HostTimeline::<seismic_vulkan::direct::Gate>::new(&vk_device).unwrap();
        let mut parked_batch = seismic_vulkan::direct::DirectBatch::unmeasured(&vk_device).unwrap();
        parked_batch.wait_timeline(&gate, 1);
        let parked_submission = parked_batch.commit().unwrap();

        // Trigger pool compaction while the host gate is parked (mirrors
        // `HostTier` / `Experts` shrink or `drain_owed` running concurrently).
        let returned_while_parked = pool.return_freed(4 * granule).unwrap();

        // A gate-answering worker (e.g. `expert-compute` running
        // `LandedRecord::convert` -> `Records::hold` -> `wait_adopted()`)
        // MUST NOT deadlock waiting behind the parked host gate it needs to open.
        let view = slabs.slab_region(7, 0).unwrap().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let res = view.wait_adopted();
            let _ = tx.send(res);
        });
        let waited = rx.recv_timeout(std::time::Duration::from_secs(2));
        // Always open the gate so teardown does not hang even if the assertion fails.
        gate.signal(1).unwrap();
        parked_submission.finish().unwrap();
        worker.join().unwrap();

        let waited = waited.expect("wait_adopted() deadlocked behind parked Vulkan host gate");
        waited.expect("wait_adopted() succeeded");
        assert_eq!(
            returned_while_parked, 0,
            "vacating a fragmented block must defer while a Vulkan host gate is parked"
        );
        assert!(pool.owed() >= 4 * granule, "owed bytes remain pending for the next boundary");

        // Once the host gate has opened and the parked flight settled, draining
        // owed bytes vacates block 1 cleanly and preserves slot 7's contents.
        let returned_after = pool.return_freed(0).unwrap();
        assert!(
            returned_after >= block,
            "drain_owed must vacate block 1 (>= {block} B) once gate opens, got {returned_after}"
        );
        pool.wait_release_idle();
        assert_eq!(tally.held(), absent + one_block_held);
        let relocated = slabs.slab_region(7, 0).unwrap().unwrap();
        relocated.wait_adopted().unwrap();
        assert_eq!(relocated.read_to_host().unwrap(), image);
    }

    /// Regression for #527 (CUDA twin): while a host-gated `WAIT_VALUE_32`
    /// flight is active on the CUDA compute stream, `Pool::return_freed` MUST
    /// defer `Slots::adopt` immediately without blocking or holding
    /// `device.native.order`, leaving `wait_adopted()` lock-free and allowing
    /// `drain_owed()` (`return_freed(0)`) to compact cleanly once the gate
    /// opens. `Pool::return_freed_sync` waits outside `device.native.order`
    /// until the gate opens and then completes the compaction.
    #[test]
    fn cuda_return_freed_while_host_gated_defers_and_never_deadlocks_wait_adopted() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let topology = catalog.topology();
        let Some(id) = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic_lang::registry::BackendName::Cuda)
            .map(|executor| executor.id())
        else {
            return;
        };
        let Ok(device) = catalog.open(id) else {
            return;
        };
        let cuda_device = match &device.kind {
            crate::backends::OpenedKind::Cuda(opened) => opened.service().clone(),
            _ => unreachable!("selected CUDA executor"),
        };
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::Shared).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18); // 4 granules per block
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::Shared, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::Shared, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&Charges::tally(&device), &pool, geometry, &[]).unwrap();
        slabs.add_slabs(8, SlabFill::Zeroed).unwrap();
        // Vulkan rounds each block allocation up to at least the device's
        // minimum memory object size, so each pool block may charge >= `block`.
        let held_two_blocks = tally.held();
        assert!(
            held_two_blocks >= absent + 2 * block,
            "expected at least two blocks ({} B) above absent ({absent} B), got {held_two_blocks}",
            2 * block
        );
        let one_block_held = (held_two_blocks - absent) / 2;

        let image: Vec<u8> = (0..8i32).flat_map(|v| (v + 77).to_le_bytes()).collect();
        {
            let view = slabs.slab_region(7, 0).unwrap().unwrap();
            view.write_from_host(&image).unwrap();
        }
        for slot in [1, 4, 5, 6] {
            assert!(slabs.free_slab(slot).unwrap());
        }

        // Park a real host-gated WAIT_VALUE_32 flight on the CUDA compute stream.
        let gate = seismic_cuda::direct::HostWord::new(&cuda_device).unwrap();
        let mut parked_batch =
            seismic_cuda::direct::DirectBatch::unobserved(&cuda_device, seismic_cuda::NativeStream::Compute).unwrap();
        parked_batch.wait_word(&gate, 1).unwrap();
        let parked_submission = parked_batch.commit_no_sync().unwrap();

        // `Pool::return_freed` must return IMMEDIATELY (deferred, not blocking
        // inside `drain_host_gated_flights()` while holding `device.native.order`).
        let pool_bg = pool.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let shrinker = std::thread::spawn(move || {
            let _ = tx.send(pool_bg.return_freed(4 * granule));
        });
        let returned_while_parked = rx.recv_timeout(std::time::Duration::from_secs(2));

        // `wait_adopted()` on slot 7 must succeed immediately without blocking
        // behind the parked host gate.
        let view = slabs.slab_region(7, 0).unwrap().unwrap();
        assert!(view.is_adopted());
        view.wait_adopted().unwrap();
        drop(view);

        // Always open the gate so teardown never hangs.
        gate.store(1);
        parked_submission.finish().unwrap();
        shrinker.join().unwrap();

        let returned_while_parked = returned_while_parked
            .expect("Pool::return_freed blocked behind parked CUDA WAIT_VALUE_32 flight")
            .unwrap();
        assert_eq!(
            returned_while_parked, 0,
            "vacating a fragmented block must defer while a CUDA host gate is parked"
        );
        assert!(pool.owed() >= 4 * granule);

        // Once the gate opens and the flight settles, draining owed bytes
        // vacates block 1 cleanly and preserves slot 7's contents.
        assert_eq!(pool.return_freed(0).unwrap(), one_block_held, "drain_owed vacates block 1 once gate opens");
        pool.wait_release_idle();
        assert_eq!(tally.held(), absent + one_block_held);
        let relocated = slabs.slab_region(7, 0).unwrap().unwrap();
        relocated.wait_adopted().unwrap();
        assert_eq!(relocated.read_to_host().unwrap(), image);
        drop(relocated);

        // Also verify `return_freed_sync`: when a second host-gated flight is
        // parked, `return_freed_sync` waits outside `native.order` until the
        // gate opens, then completes the compaction and drops the freed block.
        slabs.add_slabs(4, SlabFill::Zeroed).unwrap();
        assert_eq!(tally.held(), absent + 2 * one_block_held);
        let image2: Vec<u8> = (0..8i32).flat_map(|v| (v + 91).to_le_bytes()).collect();
        {
            let view = slabs.slab_region(6, 0).unwrap().unwrap();
            view.write_from_host(&image2).unwrap();
        }
        for slot in [0, 1, 4, 5] {
            assert!(slabs.free_slab(slot).unwrap());
        }
        let gate2 = seismic_cuda::direct::HostWord::new(&cuda_device).unwrap();
        let mut parked_batch2 =
            seismic_cuda::direct::DirectBatch::unobserved(&cuda_device, seismic_cuda::NativeStream::Compute).unwrap();
        parked_batch2.wait_word(&gate2, 1).unwrap();
        let parked_submission2 = parked_batch2.commit_no_sync().unwrap();

        let pool_sync = pool.clone();
        let (sync_tx, sync_rx) = std::sync::mpsc::channel();
        let sync_thread = std::thread::spawn(move || {
            let _ = sync_tx.send(pool_sync.return_freed_sync(4 * granule));
        });
        assert!(
            sync_rx.recv_timeout(std::time::Duration::from_millis(30)).is_err(),
            "return_freed_sync waits while host gate is parked"
        );
        gate2.store(1);
        parked_submission2.finish().unwrap();
        let sync_returned = sync_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("return_freed_sync must complete once host gate opens")
            .unwrap();
        sync_thread.join().unwrap();
        assert_eq!(sync_returned, one_block_held);
        assert_eq!(tally.held(), absent + one_block_held);
        let relocated2 = slabs.slab_region(6, 0).unwrap().unwrap();
        assert!(relocated2.is_adopted(), "return_freed_sync settles pending adopts");
        assert_eq!(relocated2.read_to_host().unwrap(), image2);
    }

    /// Regression for BUG-002 AB-BA lock-order inversion between
    /// `device.native.order` and CUDA `StackGrowth::memory_gate`:
    ///
    /// - Phase 1 (exact live BUG-002 repro): Thread A holds `device.native.order`
    ///   (simulating `magnitude-executor` inside `submit_after_transfers_inner`)
    ///   while Thread B (`expert-bank-resize`) enters `SlabStore::add_slabs` ->
    ///   `Slots::point_many` -> `moves::submit`; Thread A then enters
    ///   `DirectBatch::wait_word` -> `Context::begin_host_gated_flight()`.
    ///   Previously, `moves::prepare()` acquired `changing_memory()` OUTSIDE
    ///   `device.native.order` and then blocked on `device.native.order`,
    ///   causing a 100% deterministic AB-BA deadlock.
    /// - Phase 2 (exact `Slots::adopt` / `moves::try_prepare` AB-BA repro):
    ///   Same rendezvous with `Pool::return_freed` (`Slots::adopt` ->
    ///   `moves::try_prepare` -> `try_submit_prepared`). Previously,
    ///   `try_prepare` held `try_changing_memory()` across `device.native.order`
    ///   and AB-BA deadlocked identically. Now `IfUnheld` checks
    ///   `try_drain_host_gated_flights()` atomically INSIDE `device.native.order`
    ///   and defers cleanly without blocking.
    /// - Phase 3: Concurrent stress loop combining `add_slabs`, `free_slabs`,
    ///   `return_freed`, and host-gated compute submissions.
    #[test]
    fn cuda_point_many_and_adopt_never_deadlock_with_concurrent_host_gated_submissions() {
        use std::sync::mpsc;
        use std::time::Duration;

        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let topology = catalog.topology();
        let Some(id) = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic_lang::registry::BackendName::Cuda)
            .map(|executor| executor.id())
        else {
            return;
        };
        let Ok(device) = catalog.open(id) else {
            return;
        };
        let cuda_device = match &device.kind {
            crate::backends::OpenedKind::Cuda(opened) => opened.service().clone(),
            _ => unreachable!("selected CUDA executor"),
        };
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18); // 4 granules per block
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = Arc::new(SlabStore::in_pool(&Charges::tally(&device), &pool, geometry, &[]).unwrap());
        // Pre-allocate 2 blocks (8 granules) and free slots 4..8 so `add_slabs`
        // hits `Slots::point_many` -> `moves::submit` directly without waiting
        // on `pool.grow_once()`.
        slabs.add_slabs(8, SlabFill::Unwritten).unwrap();
        let one_block_held = (tally.held() - absent) / 2;
        assert!(one_block_held >= block);
        slabs.free_slabs(&[4, 5, 6, 7]).unwrap();

        // --- Phase 1: deterministic AB-BA repro for `Slots::point_many` (`moves::submit`) ---
        {
            let order_guard = device.native.lock_order();
            let (entered_tx, entered_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let slabs_bg = Arc::clone(&slabs);
            let resizer = std::thread::spawn(move || {
                let _ = entered_tx.send(());
                let res = slabs_bg.add_slabs(2, SlabFill::Unwritten);
                let _ = done_tx.send(res);
            });
            entered_rx.recv().unwrap();
            // Give `resizer` time to enter `moves::submit` and contend on `device.native.order`.
            std::thread::sleep(Duration::from_millis(20));

            // While STILL holding `device.native.order`, enter `begin_host_gated_flight()`
            // via `DirectBatch::wait_word`, mirroring `submit_after_transfers_inner` ->
            // `DirectBatch::replay`.
            let gate = seismic_cuda::direct::HostWord::new(&cuda_device).unwrap();
            let mut batch = seismic_cuda::direct::DirectBatch::unobserved(
                &cuda_device,
                seismic_cuda::NativeStream::Compute,
            )
            .unwrap();
            batch.wait_word(&gate, 1).unwrap();
            let sub = batch.commit_no_sync().unwrap();
            drop(order_guard);

            // `resizer` MUST complete `add_slabs` (`point_many`) immediately even
            // while `sub` is still parked on `gate`!
            let added = done_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("BUG-002 AB-BA deadlock: Slots::point_many stalled against host-gated submission")
                .unwrap();
            assert_eq!(added, vec![4, 5]);
            gate.store(1);
            sub.finish().unwrap();
            resizer.join().unwrap();
        }

        // --- Phase 2: deterministic AB-BA repro for `Slots::adopt` (`moves::try_prepare`) ---
        {
            slabs.add_slabs(2, SlabFill::Unwritten).unwrap(); // slots 6, 7 backed
            let image: Vec<u8> = (0..8i32).flat_map(|v| (v + 313).to_le_bytes()).collect();
            {
                let view = slabs.slab_region(7, 0).unwrap().unwrap();
                view.write_from_host(&image).unwrap();
            }
            // Free 4 granules across the two blocks so block 1 has only slot 7 live
            // and `return_freed` enters `vacate_emptiest` -> `Slots::adopt`.
            slabs.free_slabs(&[1, 4, 5, 6]).unwrap();

            let order_guard = device.native.lock_order();
            let (entered_tx, entered_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let pool_bg = pool.clone();
            let compactor = std::thread::spawn(move || {
                let _ = entered_tx.send(());
                let res = pool_bg.return_freed(4 * granule);
                let _ = done_tx.send(res);
            });
            entered_rx.recv().unwrap();
            // Give `compactor` time to pass `moves::try_prepare` and contend on `device.native.order`.
            std::thread::sleep(Duration::from_millis(20));

            let gate = seismic_cuda::direct::HostWord::new(&cuda_device).unwrap();
            let mut batch = seismic_cuda::direct::DirectBatch::unobserved(
                &cuda_device,
                seismic_cuda::NativeStream::Compute,
            )
            .unwrap();
            batch.wait_word(&gate, 1).unwrap();
            let sub = batch.commit_no_sync().unwrap();
            drop(order_guard);

            let returned = done_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("BUG-002 AB-BA deadlock: Slots::adopt stalled against host-gated submission")
                .unwrap();
            assert_eq!(
                returned, 0,
                "Slots::adopt must defer atomically inside native.order once host-gated flight started"
            );
            gate.store(1);
            sub.finish().unwrap();
            compactor.join().unwrap();

            // Drain owed bytes after the gate opens and verify slot 7's data survived.
            assert_eq!(pool.return_freed(0).unwrap(), one_block_held);
            pool.wait_release_idle();
            let relocated = slabs.slab_region(7, 0).unwrap().unwrap();
            relocated.wait_adopted().unwrap();
            assert_eq!(relocated.read_to_host().unwrap(), image);
        }

        // --- Phase 3: concurrent stress between resize/point_many and host-gated flights ---
        {
            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);
            let slabs_bg = Arc::clone(&slabs);
            let pool_bg = pool.clone();
            let resizer = std::thread::spawn(move || {
                let mut iter = 0usize;
                while !stop_bg.load(Ordering::Acquire) {
                    if let Ok(added) = slabs_bg.add_slabs(1, SlabFill::Unwritten) {
                        slabs_bg.free_slabs(&added).unwrap();
                    }
                    if iter.is_multiple_of(4) {
                        let _ = pool_bg.return_freed(0);
                    }
                    iter += 1;
                }
            });

            let (stress_tx, stress_rx) = mpsc::channel();
            let dev_stress = device.clone();
            let cuda_stress = cuda_device.clone();
            let submitter = std::thread::spawn(move || {
                for i in 0u32..48 {
                    let gate = seismic_cuda::direct::HostWord::new(&cuda_stress).unwrap();
                    let sub = {
                        let _order = dev_stress.native.lock_order();
                        let mut batch = seismic_cuda::direct::DirectBatch::unobserved(
                            &cuda_stress,
                            seismic_cuda::NativeStream::Compute,
                        )
                        .unwrap();
                        batch.wait_word(&gate, i + 1).unwrap();
                        batch.commit_no_sync().unwrap()
                    };
                    gate.store(i + 1);
                    sub.finish().unwrap();
                }
                let _ = stress_tx.send(());
            });

            stress_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("concurrent host-gated submissions + slab resize/adopt deadlocked");
            stop.store(true, Ordering::Release);
            submitter.join().unwrap();
            resizer.join().unwrap();
        }
    }

    /// `Pool::return_empty_blocks` drops idle empty blocks synchronously so
    /// rollback callers immediately observe reduced `tally.held()` without
    /// waiting on a background drop thread, while leaving non-empty blocks
    /// untouched.
    #[test]
    fn return_empty_blocks_drops_idle_empty_blocks_synchronously() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::DeviceOnly).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18); // 4 granules per block
        let charges = PoolCharges::one(&Charges::in_store(&device, Contract::DeviceOnly, Arc::new(tally.clone())));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, block).unwrap();
        let absent = tally.held();
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 8 * 4,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&crate::memory::Charges::tally(&device), &pool, geometry, &[]).unwrap();
        assert_eq!(slabs.add_slabs(5, SlabFill::Unwritten).unwrap(), vec![0, 1, 2, 3, 4]);
        assert_eq!(tally.held(), absent + 2 * block);

        // Freeing slot 4 empties block 1 while block 0 keeps slots 0..4 live.
        assert!(slabs.free_slab(4).unwrap());
        assert_eq!(pool.return_empty_blocks(), block);
        assert_eq!(
            tally.held(),
            absent + block,
            "return_empty_blocks must drop idle empty blocks synchronously before returning"
        );
        assert!(!pool.releasing());
    }

    /// Issue #991 regression: on a host-mapped (`Contract::Upload`) `SlabStore`,
    /// overwriting live table entries (`free_slabs`, `permute_slots`) while
    /// device work is in flight on the pool's `AccessGroup` must route through
    /// ordered `moves::submit` (`device_repoints` increments) rather than an
    /// unordered host `AtomicU64::store`. When idle, `add_slabs` and
    /// `free_slabs` take the host fast path without incrementing
    /// `device_repoints`.
    #[test]
    fn host_mapped_live_repoints_order_behind_in_flight_work_on_upload_store() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let id = catalog.resolve(seismic_topology::ExecutorSelector::HostCpu).unwrap();
        let device = catalog.open(id).unwrap();
        let topology = catalog.topology();
        let store = topology.first_store(topology.executor(id).unwrap(), Contract::Upload).unwrap();
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18);
        let pool_charges = PoolCharges::one(&Charges::in_store(&device, Contract::Upload, Arc::new(tally)));
        let pool = Pool::open(&pool_charges, Contract::Upload, granule, block).unwrap();
        let charges = crate::memory::Charges::tally(&device);
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[]).unwrap();
        assert!(
            slabs.slots.table.storage().host_address().is_some(),
            "Upload table must be host-addressable"
        );

        let read_entry = |slot: usize| -> u64 {
            let base = slabs.slots.table.storage().host_address().unwrap();
            let offset = slabs.slots.entry(0, slot) as usize;
            unsafe { AtomicU64::from_ptr(base.as_ptr().add(offset).cast()).load(Ordering::Acquire) }
        };

        // Idle `add_slabs` and `free_slabs` use the host fast path (zero `device_repoints`).
        assert_eq!(slabs.add_slabs(4, SlabFill::Unwritten).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(slabs.device_repoints(), 0, "idle add_slabs uses host fast path");
        assert_ne!(read_entry(3), slabs.slots.absent);

        assert_eq!(slabs.free_slabs(&[3]).unwrap(), 1);
        assert_eq!(slabs.device_repoints(), 0, "idle free_slabs takes exclusive try_acquire fast path");
        assert_eq!(read_entry(3), slabs.slots.absent);

        // Record in-flight GPU work on the pool's AccessGroup (on an independent
        // queue so CPU's synchronous `moves::submit` completion on `Compute` does
        // not replace the synthetic in-flight fence between checks).
        let flight = Arc::new(Flight::default());
        pool.0.absent.allocation.record_device_use(
            DeviceQueue::Transfer(0),
            Arc::new(InFlight(flight.clone())),
            false,
        );

        // `free_slabs` on a live slot must route through ordered `moves::submit`.
        let repoints_before_free = slabs.device_repoints();
        assert_eq!(slabs.free_slabs(&[2]).unwrap(), 1);
        assert_eq!(
            slabs.device_repoints(),
            repoints_before_free + 1,
            "free_slabs with in-flight work must submit an ordered repoint"
        );
        assert_eq!(read_entry(2), slabs.slots.absent);

        // `permute_slots` on live slots must also route through ordered `moves::submit`.
        let addr_0 = read_entry(0);
        let addr_1 = read_entry(1);
        let repoints_before_perm = slabs.device_repoints();
        slabs.permute_slots(&[(0, 1), (1, 0)], None, &charges).unwrap();
        assert_eq!(
            slabs.device_repoints(),
            repoints_before_perm + 1,
            "permute_slots with in-flight work must submit an ordered repoint"
        );
        assert_eq!(read_entry(0), addr_1);
        assert_eq!(read_entry(1), addr_0);

        // `add_slabs` on previously unbacked slots while `InFlight` is still active
        // succeeds cleanly via the host fast path (no prior device repoint still pending).
        let repoints_before_add = slabs.device_repoints();
        let added = slabs.add_slabs(1, SlabFill::Unwritten).unwrap();
        assert_eq!(added, vec![2]);
        assert_eq!(
            slabs.device_repoints(),
            repoints_before_add,
            "add_slabs on previously unbacked slot does not need ordered repoint when no prior repoint is pending"
        );
        assert_ne!(read_entry(2), slabs.slots.absent);

        flight.complete();
    }

    /// Issue #991 live GPU regression: on a host-mapped (`Contract::Upload`)
    /// `SlabStore` on Metal (and any GPU backend supporting `Contract::Upload`),
    /// `free_slabs` while in-flight GPU work is active on the pool's
    /// `AccessGroup` must NOT mutate the host-visible table entry until that
    /// in-flight work completes.
    #[test]
    fn host_mapped_free_slabs_does_not_overwrite_table_entry_while_gpu_work_in_flight() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let topology = catalog.topology();
        let Some(id) = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() != seismic_lang::registry::BackendName::Cpu)
            .map(|executor| executor.id())
        else {
            return;
        };
        let Ok(device) = catalog.open(id) else {
            return;
        };
        let Some(store) = topology.first_store(topology.executor(id).unwrap(), Contract::Upload) else {
            return;
        };
        let tally = crate::memory::Tally::unbounded(topology.store_identity(store).unwrap());
        let (granule, block) = (1 << 16, 1 << 18);
        let pool_charges = PoolCharges::one(&Charges::in_store(&device, Contract::Upload, Arc::new(tally)));
        let pool = Pool::open(&pool_charges, Contract::Upload, granule, block).unwrap();
        let charges = crate::memory::Charges::tally(&device);
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 32,
            capacity: 8,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = Arc::new(SlabStore::in_pool(&charges, &pool, geometry, &[]).unwrap());
        let Some(table_base) = slabs.slots.table.storage().host_address() else {
            return;
        };
        let read_entry = |slot: usize| -> u64 {
            let offset = slabs.slots.entry(0, slot) as usize;
            unsafe { AtomicU64::from_ptr(table_base.as_ptr().add(offset).cast()).load(Ordering::Acquire) }
        };

        assert_eq!(slabs.add_slabs(2, SlabFill::Unwritten).unwrap(), vec![0, 1]);
        let live_addr = read_entry(1);
        assert_ne!(live_addr, slabs.slots.absent);

        #[cfg(target_os = "macos")]
        if matches!(device.kind, crate::backends::OpenedKind::Metal(_)) {
            let flight = Arc::new(Flight::default());
            pool.0.absent.allocation.record_device_use(
                DeviceQueue::Native(crate::native::NativeQueue::Compute),
                Arc::new(InFlight(flight.clone())),
                false,
            );
            let slabs_bg = Arc::clone(&slabs);
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let handle = std::thread::spawn(move || {
                let res = slabs_bg.free_slabs(&[1]);
                let _ = done_tx.send(res);
            });
            // While `flight` is still running, Metal's `moves::submit` holds off
            // behind `domain.acquire(true)` and must not overwrite `table[1]`.
            std::thread::sleep(std::time::Duration::from_millis(25));
            assert_eq!(
                read_entry(1),
                live_addr,
                "Metal free_slabs must not overwrite live table entry while GPU work is in flight"
            );
            assert!(
                done_rx.try_recv().is_err(),
                "Metal ordered repoint must wait for in-flight GPU work before mutating table"
            );
            flight.complete();
            assert_eq!(
                done_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .expect("Metal free_slabs completes once in-flight work finishes")
                    .unwrap(),
                1
            );
            handle.join().unwrap();
            assert_eq!(
                read_entry(1),
                slabs.slots.absent,
                "table entry points to absent once in-flight work completed"
            );
            return;
        }

        // On non-Metal GPU backends (Vulkan/CUDA), verify `free_slabs` submits
        // a device-ordered repoint (`device_repoints += 1`) without blocking on
        // the mock `InFlight` completion.
        let flight = Arc::new(Flight::default());
        pool.0.absent.allocation.record_device_use(
            DeviceQueue::Native(crate::native::NativeQueue::Compute),
            Arc::new(InFlight(flight.clone())),
            false,
        );
        let before = slabs.device_repoints();
        assert_eq!(slabs.free_slabs(&[1]).unwrap(), 1);
        assert_eq!(
            slabs.device_repoints(),
            before + 1,
            "GPU free_slabs with in-flight work must submit an ordered device repoint"
        );
        flight.complete();
    }
}
