//! Block sub-allocation shared by the backends that own their device memory
//! (CUDA, Vulkan). Device memory is taken from the driver in blocks, and an
//! allocation is a range of a block, so a model's many small tensors cost
//! no per-allocation driver rounding. Blocks grow from 64 MiB to the cap; a
//! request of more than half the first block gets a block of its own. A
//! block is charged whole to its backend's own ledger entry
//! ([`charge_block`]), and each range is carved from it for the entry the
//! allocation names, so a block's free space is the backend's own bytes.

use crate::errors::ExecutionError;
use seismic_memory::entry::{Change, Charge, Entry, Wiring};
use std::sync::Arc;

pub const FIRST_BLOCK_BYTES: u64 = 64 << 20;
/// Maximum size of a per-owner shared block (`64 MiB → 128 MiB`).
///
/// Allocations above `FIRST_BLOCK_BYTES / 2` (`32 MiB`, [`takes_own_block`])
/// already take their own dedicated block, so only `<= 32 MiB` tensors share
/// blocks. Because blocks are strictly per-owner (`belongs_to(entry)`), any
/// uncarved tail left in an owner's final shared block after static weight
/// loading is permanently stranded on the device's own entry (`compute_bytes`).
/// Capping shared blocks at `128 MiB` keeps a `4:1` ratio above `32 MiB`
/// (low internal fragmentation and low driver allocation count well below
/// Vulkan's `4096` `maxMemoryAllocationCount`) while bounding worst-case
/// per-owner final-block stranding to `< 128 MiB` instead of `512 MiB–1 GiB`.
pub const SHARED_BLOCK_CAP_BYTES: u64 = 128 << 20;
pub const BLOCK_CAP_BYTES: u64 = 1 << 30;

/// The free ranges `(offset, bytes)` of one block, sorted and coalesced.
#[derive(Debug)]
pub struct FreeRanges {
    bytes: u64,
    free: Vec<(u64, u64)>,
}

impl FreeRanges {
    pub fn new(bytes: u64) -> Self {
        Self {
            bytes,
            free: vec![(0, bytes)],
        }
    }

    /// The offset of a range of `bytes` aligned to `alignment`, first fit.
    pub fn take(&mut self, bytes: u64, alignment: u64) -> Option<u64> {
        let (index, start) = self
            .free
            .iter()
            .enumerate()
            .find_map(|(index, (offset, size))| {
                let start = offset.next_multiple_of(alignment);
                (start + bytes <= offset + size).then_some((index, start))
            })?;
        let (offset, size) = self.free.remove(index);
        if start + bytes < offset + size {
            self.free
                .insert(index, (start + bytes, offset + size - start - bytes));
        }
        if start > offset {
            self.free.insert(index, (offset, start - offset));
        }
        Some(start)
    }

    /// Return a range; true when the block is entirely free afterwards.
    pub fn give(&mut self, offset: u64, bytes: u64) -> bool {
        let free = &mut self.free;
        let index = free.partition_point(|(start, _)| *start < offset);
        free.insert(index, (offset, bytes));
        if index + 1 < free.len() && free[index].0 + free[index].1 == free[index + 1].0 {
            free[index].1 += free.remove(index + 1).1;
        }
        if index > 0 && free[index - 1].0 + free[index - 1].1 == free[index].0 {
            free[index - 1].1 += free.remove(index).1;
        }
        free.len() == 1 && free[0] == (0, self.bytes)
    }

    /// Unallocated bytes of the block.
    pub fn free_bytes(&self) -> u64 {
        self.free.iter().map(|(_, bytes)| bytes).sum()
    }
}

/// A block as the packing rule sees it: its size, whether it is an
/// allocation's own (`takes_own_block`), and its free ranges. The backends'
/// blocks and a replay's (`Packing`) are placed by the same rule.
pub trait PackedBlock {
    fn bytes(&self) -> u64;
    fn own(&self) -> bool;
    /// The offset of a range taken from the block's free ranges, first fit.
    fn take(&self, bytes: u64, alignment: u64) -> Option<u64>;
}

impl<B: PackedBlock> PackedBlock for std::sync::Arc<B> {
    fn bytes(&self) -> u64 {
        (**self).bytes()
    }
    fn own(&self) -> bool {
        (**self).own()
    }
    fn take(&self, bytes: u64, alignment: u64) -> Option<u64> {
        (**self).take(bytes, alignment)
    }
}

/// Where an allocation goes among `blocks` matching `eligible`, in order:
/// the first shared block with a free range that fits it, and the range's offset.
pub fn first_fit_where<B: PackedBlock>(
    blocks: &[B],
    bytes: u64,
    alignment: u64,
    mut eligible: impl FnMut(&B) -> bool,
) -> Option<(usize, u64)> {
    blocks
        .iter()
        .enumerate()
        .filter(|(_, block)| !block.own() && eligible(block))
        .find_map(|(index, block)| block.take(bytes, alignment).map(|offset| (index, offset)))
}

/// Where an allocation goes among `blocks`, in order: the first shared block
/// with a free range that fits it, and the range's offset.
pub fn first_fit<B: PackedBlock>(blocks: &[B], bytes: u64, alignment: u64) -> Option<(usize, u64)> {
    first_fit_where(blocks, bytes, alignment, |_| true)
}

/// The largest shared block matching `eligible`, the one a new shared block doubles.
pub fn largest_shared_where<B: PackedBlock>(
    blocks: &[B],
    mut eligible: impl FnMut(&B) -> bool,
) -> Option<u64> {
    blocks
        .iter()
        .filter(|block| !block.own() && eligible(block))
        .map(PackedBlock::bytes)
        .max()
}

/// The largest shared block, the one a new shared block doubles.
pub fn largest_shared<B: PackedBlock>(blocks: &[B]) -> Option<u64> {
    largest_shared_where(blocks, |_| true)
}

/// A replay of the packing rule over a sequence of allocations, holding
/// only the blocks' sizes and free ranges: the device memory a backend's
/// blocks hold for those allocations, and what of it no allocation uses,
/// without a device. Every new shared block is the doubled one, as where
/// the backend's own entry admits it: the most free space the sequence
/// leaves.
pub struct Packing {
    cap: u64,
    granularity: u64,
    minimum_alignment: u64,
    /// Optional remaining spare budget on `own` (`None` = roomy, nominal
    /// `block_bytes`; `Some(spare)` = pressure-limited, applying the exact
    /// same halving rule as `charge_block_for`). Signed so mandatory
    /// granularity slack exceeding available spare is retained as debt across
    /// later carves rather than saturated to 0 and wrongly credited back.
    spare_budget: Option<i128>,
    /// Optional remaining unallocated claim bytes per owner, mirroring runtime
    /// `Entry::remaining_claim_bytes()` to cap new shared blocks before halving.
    owner_remaining: std::collections::BTreeMap<usize, u64>,
    blocks: Vec<ReplayedBlock>,
}

struct ReplayedBlock {
    owner: usize,
    bytes: u64,
    own: bool,
    free: std::cell::RefCell<FreeRanges>,
}

impl PackedBlock for ReplayedBlock {
    fn bytes(&self) -> u64 {
        self.bytes
    }
    fn own(&self) -> bool {
        self.own
    }
    fn take(&self, bytes: u64, alignment: u64) -> Option<u64> {
        self.free.borrow_mut().take(bytes, alignment)
    }
}

impl Packing {
    /// The blocks of a backend whose blocks are at most `cap`, in whole
    /// `granularity` units, with ranges at least `minimum_alignment` aligned.
    pub fn new(cap: u64, granularity: u64, minimum_alignment: u64) -> Self {
        Self {
            cap,
            granularity,
            minimum_alignment,
            spare_budget: None,
            owner_remaining: std::collections::BTreeMap::new(),
            blocks: Vec::new(),
        }
    }

    /// Constrain new shared blocks to `spare` bytes of uncarved slack on the
    /// store's own entry, applying the exact same halving rule as
    /// [`charge_block_for`].
    pub fn with_spare_budget(mut self, spare: u64) -> Self {
        self.spare_budget = Some(i128::from(spare));
        self
    }

    /// Supply each owner's total pre-claimed bytes so new shared blocks are
    /// capped against remaining claim bytes before halving, matching runtime
    /// `Entry::remaining_claim_bytes()` in [`charge_block_for`].
    pub fn with_owner_claims(mut self, claims: impl IntoIterator<Item = (usize, u64)>) -> Self {
        self.owner_remaining = claims.into_iter().collect();
        self
    }

    /// Place an allocation of `bytes` aligned to `alignment`, as the
    /// backend's blocks would, under owner `0`.
    pub fn allocate(&mut self, bytes: u64, alignment: u64) -> Result<(), ExecutionError> {
        self.allocate_for_owner(0, bytes, alignment)
    }

    /// Place an allocation of `bytes` aligned to `alignment` for ledger-entry
    /// `owner`, matching the exact runtime placement, claim-bounding, and
    /// halving rules of CUDA and Vulkan (`first_fit_where`,
    /// `largest_shared_where`, `Entry::remaining_claim_bytes`, and
    /// [`charge_block_for`] halving when [`Self::with_spare_budget`] is set).
    pub fn allocate_for_owner(
        &mut self,
        owner: usize,
        bytes: u64,
        alignment: u64,
    ) -> Result<(), ExecutionError> {
        let bytes = bytes.max(1);
        let alignment = alignment.max(self.minimum_alignment);
        let remaining_after = self.owner_remaining.get_mut(&owner).map(|rem| {
            *rem = rem.saturating_sub(bytes);
            *rem
        });
        if let Some((_, _)) =
            first_fit_where(&self.blocks, bytes, alignment, |block| block.owner == owner)
        {
            if let Some(spare) = &mut self.spare_budget {
                *spare += i128::from(bytes);
            }
            return Ok(());
        }
        let own = takes_own_block(bytes, self.cap);
        let needed = bytes
            .checked_next_multiple_of(self.granularity)
            .ok_or_else(|| {
                ExecutionError::AllocationFailed(format!(
                    "block allocation of {bytes} bytes overflows granularity {}",
                    self.granularity
                ))
            })?;
        let mut nominal = block_bytes(
            largest_shared_where(&self.blocks, |block| block.owner == owner),
            self.cap,
            bytes,
            self.granularity,
        );
        if let Some(remaining) = remaining_after {
            let entry_cap = bytes
                .saturating_add(remaining)
                .checked_next_multiple_of(self.granularity)
                .unwrap_or(u64::MAX);
            nominal = nominal.min(entry_cap).max(needed);
        }
        let size = match &mut self.spare_budget {
            Some(spare) => {
                let mut candidate = nominal;
                while i128::from(candidate - bytes) > *spare && candidate > needed {
                    candidate = halve_block_candidate(candidate, needed, self.granularity);
                }
                *spare -= i128::from(candidate - bytes);
                candidate
            }
            None => nominal,
        };
        let mut free = FreeRanges::new(size);
        free.take(bytes, alignment)
            .expect("a new block holds its first allocation");
        self.blocks.push(ReplayedBlock {
            owner,
            bytes: size,
            own,
            free: std::cell::RefCell::new(free),
        });
        Ok(())
    }

    /// The device memory the blocks hold.
    pub fn held_bytes(&self) -> u64 {
        self.blocks.iter().map(|block| block.bytes).sum()
    }

    /// What of the blocks no allocation uses.
    pub fn free_bytes(&self) -> u64 {
        self.blocks
            .iter()
            .map(|block| block.free.borrow().free_bytes())
            .sum()
    }

    /// Unavoidable stranded bytes under the active placement regime: every
    /// uncarved free byte remaining across all per-owner blocks (`own`,
    /// pressure-clamped, and unclamped shared blocks alike). Because CUDA and
    /// Vulkan blocks are strictly per-owner (`belongs_to(entry)`), no other
    /// ledger entry can carve from an owner's shared blocks after that owner
    /// finishes allocating, so every remaining free byte stays charged on
    /// `self.own` (`CommittedKind::Device`).
    pub fn stranded_bytes(&self) -> u64 {
        self.free_bytes()
    }
}

/// One halving step toward `needed` in whole `granularity` multiples, shared
/// by [`charge_block_for`], [`Packing::allocate_for_owner`], and backend
/// driver-OOM block step-down.
pub fn halve_block_candidate(candidate: u64, needed: u64, granularity: u64) -> u64 {
    let halved = (candidate / 2).next_multiple_of(granularity).max(needed);
    if halved < candidate { halved } else { needed }
}

/// Whether an allocation of `bytes` takes a block of its own, which nothing
/// else shares and no later block doubles: one of more than half the first
/// block (or of the cap). Sharing doubled blocks, a run of such allocations
/// (a model's expert stacks) would hold a tail of each block that fits none
/// of them and that the model's few smaller tensors never fill: 343 MiB
/// stacks two to a 1 GiB block held 5.0 GB free beside Nemotron 3.5
/// Lightning's 20.5 GB, and 450 MiB stacks 5.4 GB beside Qwen3.8 Flash
/// Next's 73.5 GB, against a one-block allowance.
pub fn takes_own_block(bytes: u64, cap: u64) -> bool {
    bytes > FIRST_BLOCK_BYTES.min(cap) / 2
}

/// The size of a new block for an allocation of `bytes`: double the largest
/// shared block (64 MiB first) up to `min(cap, SHARED_BLOCK_CAP_BYTES)`, in
/// whole `granularity` units, so many smaller allocations cost one driver
/// allocation without stranding hundreds of MiB in an owner's final shared
/// block. An allocation that takes its own block (`takes_own_block`) gets its
/// own size rounded up to the granularity.
pub fn block_bytes(largest: Option<u64>, cap: u64, bytes: u64, granularity: u64) -> u64 {
    let needed = bytes.next_multiple_of(granularity);
    let shared_cap = cap.min(SHARED_BLOCK_CAP_BYTES);
    let doubled = largest
        .map_or(FIRST_BLOCK_BYTES, |largest| largest * 2)
        .min(shared_cap);
    if takes_own_block(bytes, cap) || needed > doubled / 2 {
        needed
    } else {
        doubled
    }
}

/// The charge of a new block for an allocation of `bytes`, taken on `own`
/// (the backend's own entry, which a block's free space is) before the
/// driver allocates it, in the `change` its caller holds open
/// ([`Entry::change`]) until the block is allocated and backed by the
/// charge ([`seismic_memory::entry::Backed::allocate`]): the block [`block_bytes`] sizes where `own` admits
/// it, else only the allocation's whole granules, which leave the block no
/// free space; refused when `own` admits not even those. The block's size
/// is the charge's bytes. Blocks are a discrete device's memory (CUDA's,
/// Vulkan's), which the host OS never wires: pageable.
pub fn charge_block(
    change: &Change,
    own: &Arc<dyn Entry>,
    largest: Option<u64>,
    cap: u64,
    bytes: u64,
    granularity: u64,
) -> Result<Charge, ExecutionError> {
    let size = block_bytes(largest, cap, bytes, granularity);
    let needed = bytes.next_multiple_of(granularity);
    if size > needed {
        Charge::take_unclaimed(change, own, size, Wiring::Pageable)
            .or_else(|_| Charge::take(change, own, needed, Wiring::Pageable))
            .map_err(ExecutionError::from)
    } else {
        Charge::take(change, own, needed, Wiring::Pageable).map_err(ExecutionError::from)
    }
}

/// Like [`charge_block`], but charges the first allocation's `bytes` directly
/// to `entry` (drawing on its already-committed claim) and only the uncarved
/// block remainder `size - bytes` to `own`. Returns `(remainder, first)`.
pub fn charge_block_for(
    change: &Change,
    own: &Arc<dyn Entry>,
    entry: &Arc<dyn Entry>,
    largest: Option<u64>,
    cap: u64,
    bytes: u64,
    granularity: u64,
) -> Result<(Charge, Charge), ExecutionError> {
    let first = Charge::take(change, entry, bytes, Wiring::Pageable).map_err(ExecutionError::from)?;
    let needed = bytes.next_multiple_of(granularity);
    let mut size = block_bytes(largest, cap, bytes, granularity);
    if let Some(remaining) = entry.remaining_claim_bytes() {
        let entry_cap = bytes
            .saturating_add(remaining)
            .checked_next_multiple_of(granularity)
            .unwrap_or(u64::MAX);
        size = size.min(entry_cap).max(needed);
    }
    let take_slack = |total: u64| {
        let slack = total - bytes;
        if slack == 0 {
            Ok(Charge::took(change, own, 0, Wiring::Pageable))
        } else {
            Charge::take_unclaimed(change, own, slack, Wiring::Pageable)
        }
    };
    let mut candidate = size;
    let remainder = loop {
        match take_slack(candidate) {
            Ok(charge) => break charge,
            Err(_) if candidate > needed => {
                // Step down by half (whole granules) so a tight store still
                // opens a shared block that fits its room instead of falling
                // straight to per-tensor dedicated granules.
                candidate = halve_block_candidate(candidate, needed, granularity);
            }
            Err(_) => {
                // Mandatory driver granularity rounding (`needed - bytes < granularity`)
                // for an already-admitted `first` allocation is block slack: record it
                // on `own` rather than refusing the admitted allocation.
                break Charge::took(change, own, needed - bytes, Wiring::Pageable);
            }
        }
    };
    Ok((remainder, first))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn ranges_are_taken_aligned_and_coalesce_when_returned() {
        let mut ranges = FreeRanges::new(64);
        assert_eq!(ranges.take(10, 16), Some(0));
        assert_eq!(ranges.take(10, 16), Some(16));
        assert_eq!(ranges.free_bytes(), 44);
        assert!(!ranges.give(0, 10));
        assert!(ranges.give(16, 10));
        assert_eq!(ranges.take(65, 1), None);
    }

    /// A new shared block doubles the largest up to `SHARED_BLOCK_CAP_BYTES`
    /// (`128 MiB`, or `cap` if smaller); a request beyond half the first block
    /// takes its own size in whole granules.
    #[test]
    fn new_blocks_double_up_to_the_cap() {
        let cap = 1024 * MIB;
        let g = 2 * MIB;
        assert_eq!(block_bytes(None, cap, MIB, g), FIRST_BLOCK_BYTES);
        assert_eq!(block_bytes(Some(FIRST_BLOCK_BYTES), cap, MIB, g), SHARED_BLOCK_CAP_BYTES);
        assert_eq!(block_bytes(Some(512 * MIB), cap, MIB, g), SHARED_BLOCK_CAP_BYTES);
        assert_eq!(block_bytes(Some(512 * MIB), cap, 300 * MIB, g), 300 * MIB);
        assert_eq!(block_bytes(None, cap, 1500 * MIB + 1, g), 1502 * MIB);
    }

    /// A new block never takes more than the backend's own entry admits:
    /// near its limit the block holds only its allocation (in whole
    /// granules), and an allocation beyond it is refused with what the
    /// entry had, nothing charged.
    #[test]
    fn a_new_block_is_charged_within_what_the_entry_admits() {
        let cap = 1024 * MIB;
        let g = 2 * MIB;
        let identity = seismic_topology::StoreIdentity::HostRam;
        let tally = seismic_memory::entry::Tally::limited(identity, 100 * MIB);
        let own: Arc<dyn Entry> = Arc::new(tally.clone());
        let block = charge_block(&own.change(), &own, Some(64 * MIB), cap, 3 * MIB, g).unwrap();
        assert_eq!(block.bytes(), 4 * MIB);
        assert_eq!(tally.held(), 4 * MIB);
        drop(block);
        assert!(matches!(
            charge_block(&own.change(), &own, Some(64 * MIB), cap, 102 * MIB, g),
            Err(ExecutionError::AllocationCapacity { available, .. }) if available == 100 * MIB
        ));
        assert_eq!(tally.held(), 0);
        tally.bound(u64::MAX);
        assert_eq!(
            charge_block(&own.change(), &own, Some(64 * MIB), cap, MIB, g).unwrap().bytes(),
            SHARED_BLOCK_CAP_BYTES
        );
    }

    /// A replay holds what the backends' blocks would: a run of expert stacks
    /// each in a block of its own, the granule beyond each its only free
    /// space, and small tensors sharing a doubled block whose uncarved tail
    /// stays stranded on the owner until capped by `with_owner_claims`.
    #[test]
    fn a_replay_holds_each_stack_in_its_own_block_and_shares_the_small() {
        let g = 2 * MIB;
        let mut packing = Packing::new(BLOCK_CAP_BYTES, g, 256);
        for _ in 0..46 {
            packing.allocate(343 * MIB + MIB / 2, 256).unwrap();
        }
        assert_eq!(packing.held_bytes(), 46 * 344 * MIB);
        assert_eq!(packing.free_bytes(), 46 * (MIB / 2));
        assert_eq!(packing.stranded_bytes(), 46 * (MIB / 2));
        for _ in 0..100 {
            packing.allocate(MIB / 4, 256).unwrap();
        }
        assert_eq!(packing.held_bytes(), 46 * 344 * MIB + FIRST_BLOCK_BYTES);
        assert_eq!(
            packing.free_bytes(),
            46 * (MIB / 2) + FIRST_BLOCK_BYTES - 25 * MIB
        );
        // Without an entry claim cap, the 64 MiB shared block holds 39 MiB of
        // permanently uncarved tail alongside the dedicated stack tails.
        assert_eq!(packing.stranded_bytes(), packing.free_bytes());

        // With `with_owner_claims` matching the exact owner total, the small
        // tail opens a 26 MiB block (only 1 MiB granularity tail stranded).
        let total_claim = 46 * (343 * MIB + MIB / 2) + 100 * (MIB / 4);
        let mut claimed = Packing::new(BLOCK_CAP_BYTES, g, 256).with_owner_claims([(0, total_claim)]);
        for _ in 0..46 {
            claimed.allocate(343 * MIB + MIB / 2, 256).unwrap();
        }
        for _ in 0..100 {
            claimed.allocate(MIB / 4, 256).unwrap();
        }
        assert_eq!(claimed.stranded_bytes(), 46 * (MIB / 2) + MIB);
    }

    /// An allocation of more than half the first block takes a block of its
    /// own size, however large the shared blocks have grown: its tail would
    /// fit nothing its size. Half or less shares the capped shared block.
    #[test]
    fn an_allocation_beyond_half_the_first_block_takes_its_own_size() {
        let cap = 1024 * MIB;
        let g = 2 * MIB;
        assert_eq!(
            block_bytes(Some(512 * MIB), cap, 756 * MIB + 1, g),
            758 * MIB
        );
        assert_eq!(
            block_bytes(Some(512 * MIB), cap, 343 * MIB + 1, g),
            344 * MIB
        );
        assert_eq!(
            block_bytes(Some(512 * MIB), cap, 32 * MIB, g),
            SHARED_BLOCK_CAP_BYTES
        );
        assert_eq!(block_bytes(None, cap, 40 * MIB, g), 40 * MIB);
        assert!(takes_own_block(32 * MIB + 1, cap));
        assert!(!takes_own_block(32 * MIB, cap));
        assert!(takes_own_block(9 * MIB, 16 * MIB));
    }

    /// Under a tight store, `charge_block_for` charges `bytes` directly to
    /// `entry`, steps the shared block down by half to the largest power-of-two
    /// multiple of `granularity` whose slack `own` admits, and never refuses an
    /// admitted `first` allocation for mandatory granularity rounding.
    #[test]
    fn charge_block_for_steps_down_shared_block_and_tolerates_granularity_rounding() {
        let cap = 1024 * MIB;
        let g = 2 * MIB;
        let identity = seismic_topology::StoreIdentity::HostRam;
        let own_tally = seismic_memory::entry::Tally::limited(identity.clone(), 70 * MIB);
        let entry_tally = seismic_memory::entry::Tally::limited(identity, u64::MAX);
        let own: Arc<dyn Entry> = Arc::new(own_tally.clone());
        let entry: Arc<dyn Entry> = Arc::new(entry_tally.clone());

        // 70 MiB free on `own`: doubled 128 MiB is refused, halved 64 MiB fits.
        let (remainder, first) =
            charge_block_for(&own.change(), &own, &entry, Some(64 * MIB), cap, MIB / 4, g).unwrap();
        assert_eq!(first.bytes(), MIB / 4);
        assert_eq!(remainder.bytes(), 64 * MIB - MIB / 4);
        assert_eq!(entry_tally.held(), MIB / 4);
        assert_eq!(own_tally.held(), 64 * MIB - MIB / 4);
        drop((remainder, first));

        // 0 free on `own`: mandatory granularity rounding still succeeds via `took`.
        own_tally.bound(0);
        let (remainder, first) =
            charge_block_for(&own.change(), &own, &entry, Some(64 * MIB), cap, MIB / 4, g).unwrap();
        assert_eq!(first.bytes(), MIB / 4);
        assert_eq!(remainder.bytes(), g - MIB / 4);
    }

    /// A per-entry shared block is bounded by the entry's remaining claim so a
    /// small entry (e.g. 1.3 MiB binding constants) never opens a 64 MiB block
    /// whose remainder no other entry can share.
    #[test]
    fn charge_block_for_caps_shared_block_to_entry_remaining_claim() {
        struct BoundedEntry {
            tally: seismic_memory::entry::Tally,
            claim: u64,
        }
        impl Entry for BoundedEntry {
            fn store(&self) -> &seismic_topology::StoreIdentity {
                self.tally.store()
            }
            fn change(&self) -> Change {
                self.tally.change()
            }
            fn on_close(&self, closed: Box<dyn FnOnce() + Send>) {
                self.tally.on_close(closed)
            }
            fn closed(&self) -> bool {
                self.tally.closed()
            }
            fn take(
                &self,
                change: &Change,
                bytes: u64,
                wiring: Wiring,
            ) -> Result<(), seismic_memory::entry::Refused> {
                self.tally.take(change, bytes, wiring)
            }
            fn took(&self, change: &Change, bytes: u64, wiring: Wiring) {
                self.tally.took(change, bytes, wiring)
            }
            fn freed(&self, change: &Change, bytes: u64, wiring: Wiring) {
                self.tally.freed(change, bytes, wiring)
            }
            fn remaining_claim_bytes(&self) -> Option<u64> {
                Some(self.claim.saturating_sub(self.tally.held()))
            }
        }

        let cap = 1024 * MIB;
        let g = 2 * MIB;
        let identity = seismic_topology::StoreIdentity::HostRam;
        let own_tally = seismic_memory::entry::Tally::unbounded(identity.clone());
        let own: Arc<dyn Entry> = Arc::new(own_tally.clone());
        let small: Arc<dyn Entry> = Arc::new(BoundedEntry {
            tally: seismic_memory::entry::Tally::unbounded(identity.clone()),
            claim: MIB + MIB / 2,
        });

        let (remainder, first) =
            charge_block_for(&own.change(), &own, &small, None, cap, MIB + MIB / 2, g).unwrap();
        assert_eq!(first.bytes(), MIB + MIB / 2);
        assert_eq!(remainder.bytes(), MIB / 2);
        assert_eq!(first.bytes() + remainder.bytes(), 2 * MIB);
        drop((remainder, first));

        // Larger entry (10 MiB remaining) caps to 10 MiB instead of 64 MiB.
        let medium: Arc<dyn Entry> = Arc::new(BoundedEntry {
            tally: seismic_memory::entry::Tally::unbounded(identity),
            claim: 10 * MIB,
        });
        let (remainder, first) =
            charge_block_for(&own.change(), &own, &medium, None, cap, 2 * MIB, g).unwrap();
        assert_eq!(first.bytes() + remainder.bytes(), 10 * MIB);
    }

    /// Exercise the real `charge_block_for` + owner-matched `first_fit_where`
    /// allocator alongside `Packing` replay in BOTH regimes (roomy AND
    /// pressure-limited):
    /// 1. Four `1.5 MiB` allocations (`6 MiB` claim, `2 MiB` granules):
    ///    - Tight (`0.5 MiB` spare): each block halves to `2 MiB`, leaving
    ///      `0.5 MiB` that cannot fit the next `1.5 MiB` → 4 blocks (`8 MiB`
    ///      backed, `2 MiB` stranded). Replay with `with_spare_budget(0.5 MiB)`
    ///      matches `8 MiB` held and `2 MiB` stranded!
    ///    - Roomy (unbounded spare): 1 `64 MiB` block → `0` stranded (preserves
    ///      roomy admissions!).
    /// 2. `1 MiB` then `33 MiB` (`34 MiB` claim, `2 MiB` granules):
    ///    - Tight (`1 MiB` spare): `2 MiB` shared + `34 MiB` dedicated = `36 MiB`
    ///      backed, `2 MiB` stranded. Replay with `with_spare_budget(1 MiB)`
    ///      matches `36 MiB` held and `2 MiB` stranded!
    ///    - Roomy: 1 `64 MiB` block → `0` stranded!
    ///    - Split owners (`1 MiB` owner 0, `33 MiB` owner 1): `2 MiB` stranded!
    #[test]
    fn replay_matches_charge_block_for_across_roomy_and_pressure_limited_regimes() {
        let g = 2 * MIB;
        let run_real = |spare: u64, claim: u64, sizes: &[u64]| -> (u64, u64) {
            let identity = seismic_topology::StoreIdentity::HostRam;
            let own_tally = seismic_memory::entry::Tally::limited(identity.clone(), spare);
            let entry_tally = seismic_memory::entry::Tally::limited(identity, claim);
            let own: Arc<dyn Entry> = Arc::new(own_tally.clone());
            let entry: Arc<dyn Entry> = Arc::new(entry_tally.clone());
            let mut blocks: Vec<(ReplayedBlock, seismic_memory::entry::CarvableCharge)> = Vec::new();
            let mut carved_handles = Vec::new();
            for &bytes in sizes {
                let placed = blocks
                    .iter()
                    .enumerate()
                    .filter(|(_, (b, _))| !b.own())
                    .find_map(|(i, (b, _))| b.take(bytes, 256).map(|_| i));
                if let Some(i) = placed {
                    carved_handles.push(blocks[i].1.carve(&entry, bytes));
                    continue;
                }
                let largest = blocks
                    .iter()
                    .filter(|(b, _)| !b.own())
                    .map(|(b, _)| b.bytes())
                    .max();
                let (rem, first) = charge_block_for(
                    &own.change(),
                    &own,
                    &entry,
                    largest,
                    BLOCK_CAP_BYTES,
                    bytes,
                    g,
                )
                .unwrap();
                let total = first.bytes() + rem.bytes();
                let (carvable, carved) = rem.into_carvable_with_first(first);
                let mut free = FreeRanges::new(total);
                free.take(bytes, 256).unwrap();
                blocks.push((
                    ReplayedBlock {
                        owner: 0,
                        bytes: total,
                        own: takes_own_block(bytes, BLOCK_CAP_BYTES),
                        free: std::cell::RefCell::new(free),
                    },
                    carvable,
                ));
                carved_handles.push(carved);
            }
            let backed: u64 = blocks.iter().map(|(b, _)| b.bytes).sum();
            let used: u64 = sizes.iter().sum();
            drop(carved_handles);
            drop(blocks);
            (backed, backed - used)
        };

        // Case 1: Four 1.5 MiB allocations (6 MiB total) under 0.5 MiB spare.
        let four_small = [MIB + MIB / 2; 4];
        let (backed, stranded) = run_real(MIB / 2, 6 * MIB, &four_small);
        assert_eq!((backed, stranded), (8 * MIB, 2 * MIB));
        let mut tight_replay = Packing::new(BLOCK_CAP_BYTES, g, 256).with_spare_budget(MIB / 2);
        for &b in &four_small {
            tight_replay.allocate_for_owner(0, b, 256).unwrap();
        }
        assert_eq!(tight_replay.held_bytes(), backed);
        assert_eq!(tight_replay.stranded_bytes(), stranded);

        // Roomy regime: without `with_owner_claims`, an unbounded entry opens a
        // 64 MiB shared block and strands 58 MiB (`64 - 6 MiB`), which
        // `Packing::stranded_bytes()` reports accurately; WITH
        // `with_owner_claims([(0, 6 MiB)])`, `entry_cap` bounds the block to
        // 6 MiB with 0 stranded.
        let (roomy_backed, roomy_stranded) = run_real(u64::MAX, 6 * MIB, &four_small);
        assert_eq!(roomy_backed, FIRST_BLOCK_BYTES);
        assert_eq!(roomy_stranded, FIRST_BLOCK_BYTES - 6 * MIB);
        let mut roomy_replay = Packing::new(BLOCK_CAP_BYTES, g, 256);
        for &b in &four_small {
            roomy_replay.allocate_for_owner(0, b, 256).unwrap();
        }
        assert_eq!(roomy_replay.held_bytes(), roomy_backed);
        assert_eq!(roomy_replay.stranded_bytes(), roomy_stranded);
        let mut claimed_replay = Packing::new(BLOCK_CAP_BYTES, g, 256).with_owner_claims([(0, 6 * MIB)]);
        for &b in &four_small {
            claimed_replay.allocate_for_owner(0, b, 256).unwrap();
        }
        assert_eq!(claimed_replay.held_bytes(), 6 * MIB);
        assert_eq!(claimed_replay.stranded_bytes(), 0);

        // Case 2: 1 MiB then 33 MiB (34 MiB total) under 1 MiB spare.
        let one_plus_33 = [MIB, 33 * MIB];
        let (backed2, stranded2) = run_real(MIB, 34 * MIB, &one_plus_33);
        assert_eq!((backed2, stranded2), (36 * MIB, 2 * MIB));
        let mut tight_replay2 = Packing::new(BLOCK_CAP_BYTES, g, 256).with_spare_budget(MIB);
        for &b in &one_plus_33 {
            tight_replay2.allocate_for_owner(0, b, 256).unwrap();
        }
        assert_eq!(tight_replay2.held_bytes(), backed2);
        assert_eq!(tight_replay2.stranded_bytes(), stranded2);

        // Roomy regime with owner claim cap preserves 0 stranded for same-owner 1 + 33 MiB.
        let mut roomy_replay2 = Packing::new(BLOCK_CAP_BYTES, g, 256).with_owner_claims([(0, 34 * MIB)]);
        for &b in &one_plus_33 {
            roomy_replay2.allocate_for_owner(0, b, 256).unwrap();
        }
        assert_eq!(roomy_replay2.held_bytes(), 34 * MIB);
        assert_eq!(roomy_replay2.stranded_bytes(), 0);

        // Split-owner control with owner claim caps: 1 MiB (owner 0) + 33 MiB (owner 1) = 2 MiB stranded.
        let mut split = Packing::new(BLOCK_CAP_BYTES, g, 256)
            .with_owner_claims([(0, MIB), (1, 33 * MIB)]);
        split.allocate_for_owner(0, MIB, 256).unwrap();
        split.allocate_for_owner(1, 33 * MIB, 256).unwrap();
        assert_eq!(split.stranded_bytes(), 2 * MIB);

        // Mandatory slack debt is retained across carves (signed spare_budget):
        // With 0 initial spare, allocating 1 MiB incurs -1 MiB debt in a 2 MiB
        // block; carving 0.5 MiB leaves -0.5 MiB debt (still negative!), so a
        // subsequent 1.5 MiB allocation opens a clamped 2 MiB block rather than
        // wrongly treating +0.5 MiB as free spare.
        let mut debt = Packing::new(BLOCK_CAP_BYTES, g, 256)
            .with_owner_claims([(0, 3 * MIB)])
            .with_spare_budget(0);
        debt.allocate_for_owner(0, MIB, 256).unwrap();
        debt.allocate_for_owner(0, MIB / 2, 256).unwrap();
        debt.allocate_for_owner(0, MIB + MIB / 2, 256).unwrap();
        assert_eq!(debt.held_bytes(), 4 * MIB);
        assert_eq!(debt.stranded_bytes(), MIB);
    }

    /// Regression test (BUG-058): when an unbounded tally speculatively opens a
    /// `SHARED_BLOCK_CAP_BYTES` (`128 MiB`) shared block for a small allocation
    /// (e.g. `20 MiB`) and the driver only has `80 MiB` free, stepping
    /// `candidate` down with `halve_block_candidate` +
    /// `Backed::allocate_carvable_with_first_in` succeeds at `64 MiB` with
    /// exact ledger accounting; and when the driver truly has less than
    /// `needed`, it fails reporting `needed` (never `128 MiB`) and leaks zero
    /// ledger bytes.
    #[test]
    fn driver_oom_halves_speculative_shared_block_toward_needed() {
        let g = 2 * MIB;
        let bytes = 20 * MIB;
        let needed = bytes.next_multiple_of(g);
        let identity = seismic_topology::StoreIdentity::HostRam;
        let own_tally = seismic_memory::entry::Tally::unbounded(identity.clone());
        let entry_tally = seismic_memory::entry::Tally::unbounded(identity);
        let own: Arc<dyn Entry> = Arc::new(own_tally.clone());
        let entry: Arc<dyn Entry> = Arc::new(entry_tally.clone());

        // Driver has 80 MiB free: refuses 128 MiB, accepts 64 MiB.
        let change = own.change();
        let (remainder, first) = charge_block_for(
            &change,
            &own,
            &entry,
            Some(SHARED_BLOCK_CAP_BYTES),
            BLOCK_CAP_BYTES,
            bytes,
            g,
        )
        .unwrap();
        assert_eq!(remainder.bytes() + first.bytes(), SHARED_BLOCK_CAP_BYTES);
        let mut attempts = Vec::new();
        let (backed, carved) = seismic_memory::entry::Backed::allocate_carvable_with_first_in(
            &change,
            remainder,
            first,
            |charging, first_bytes| loop {
                let candidate = charging.bytes() + first_bytes;
                attempts.push(candidate);
                if candidate <= 80 * MIB {
                    break Ok(candidate);
                }
                if candidate > needed {
                    let next = halve_block_candidate(candidate, needed, g);
                    charging.shrink(candidate - next);
                } else {
                    break Err(candidate);
                }
            },
        )
        .unwrap();
        drop(change);
        assert_eq!(attempts, vec![128 * MIB, 64 * MIB]);
        assert_eq!(*backed, 64 * MIB);
        assert_eq!(backed.charge().bytes(), 64 * MIB);
        assert_eq!(entry_tally.held(), 20 * MIB);
        assert_eq!(own_tally.held(), 64 * MIB - 20 * MIB);
        drop(carved);
        drop(backed);
        assert_eq!(entry_tally.held(), 0);
        assert_eq!(own_tally.held(), 0);

        // Driver has only 10 MiB free (< 20 MiB needed): steps down to `needed`
        // and reports 20 MiB (not 128 MiB), freeing all ledger charges cleanly.
        let change = own.change();
        let (remainder, first) = charge_block_for(
            &change,
            &own,
            &entry,
            Some(SHARED_BLOCK_CAP_BYTES),
            BLOCK_CAP_BYTES,
            bytes,
            g,
        )
        .unwrap();
        let err = seismic_memory::entry::Backed::allocate_carvable_with_first_in(
            &change,
            remainder,
            first,
            |charging, first_bytes| loop {
                let candidate = charging.bytes() + first_bytes;
                if candidate <= 10 * MIB {
                    break Ok(candidate);
                }
                if candidate > needed {
                    let next = halve_block_candidate(candidate, needed, g);
                    charging.shrink(candidate - next);
                } else {
                    break Err(candidate);
                }
            },
        )
        .err()
        .unwrap();
        drop(change);
        assert_eq!(err, needed);
        assert_eq!(entry_tally.held(), 0);
        assert_eq!(own_tally.held(), 0);
    }

    /// Regression test: speculative block slack in `charge_block_for` and
    /// `charge_block` must go through `Entry::take_unclaimed`, stepping down
    /// to fit unclaimed free room without invoking `Entry::take` on `own`
    /// (which would yield caches or borrow another entry's committed claim).
    #[test]
    fn speculative_block_slack_uses_take_unclaimed_and_steps_down() {
        use std::sync::atomic::{AtomicU64, Ordering};

        struct UnclaimedOnly {
            store: seismic_topology::StoreIdentity,
            unclaimed_limit: u64,
            held: AtomicU64,
            take_calls: AtomicU64,
            take_unclaimed_calls: AtomicU64,
        }

        impl Entry for UnclaimedOnly {
            fn store(&self) -> &seismic_topology::StoreIdentity {
                &self.store
            }
            fn change(&self) -> Change {
                Change::held(())
            }
            fn on_close(&self, _closed: Box<dyn FnOnce() + Send>) {}
            fn closed(&self) -> bool {
                false
            }
            fn take(&self, _change: &Change, bytes: u64, _wiring: Wiring) -> Result<(), seismic_memory::entry::Refused> {
                self.take_calls.fetch_add(1, Ordering::Relaxed);
                self.held.fetch_add(bytes, Ordering::Relaxed);
                Ok(())
            }
            fn take_unclaimed(
                &self,
                _change: &Change,
                bytes: u64,
                _wiring: Wiring,
            ) -> Result<(), seismic_memory::entry::Refused> {
                self.take_unclaimed_calls.fetch_add(1, Ordering::Relaxed);
                let held = self.held.load(Ordering::Relaxed);
                let available = self.unclaimed_limit.saturating_sub(held);
                if bytes > available {
                    return Err(seismic_memory::entry::Refused { required: bytes, available });
                }
                self.held.fetch_add(bytes, Ordering::Relaxed);
                Ok(())
            }
            fn took(&self, _change: &Change, bytes: u64, _wiring: Wiring) {
                self.held.fetch_add(bytes, Ordering::Relaxed);
            }
            fn freed(&self, _change: &Change, bytes: u64, _wiring: Wiring) {
                self.held.fetch_sub(bytes, Ordering::Relaxed);
            }
        }

        let g = 2 * MIB;
        let identity = seismic_topology::StoreIdentity::HostRam;
        let own_inner = Arc::new(UnclaimedOnly {
            store: identity.clone(),
            unclaimed_limit: 10 * MIB,
            held: AtomicU64::new(0),
            take_calls: AtomicU64::new(0),
            take_unclaimed_calls: AtomicU64::new(0),
        });
        let own: Arc<dyn Entry> = own_inner.clone();
        let entry_tally = seismic_memory::entry::Tally::unbounded(identity);
        let entry: Arc<dyn Entry> = Arc::new(entry_tally.clone());

        let change = own.change();
        let (remainder, first) = charge_block_for(
            &change,
            &own,
            &entry,
            Some(128 * MIB),
            BLOCK_CAP_BYTES,
            1 * MIB,
            g,
        )
        .unwrap();
        // `block_bytes` proposes 256 MiB, which steps down via `take_unclaimed`
        // until slack <= 10 MiB (`8 MiB` total -> `7 MiB` slack). `own.take`
        // is never invoked.
        assert_eq!(first.bytes(), 1 * MIB);
        assert!(remainder.bytes() <= 10 * MIB, "slack {} must fit unclaimed 10 MiB", remainder.bytes());
        assert_eq!(own_inner.take_calls.load(Ordering::Relaxed), 0);
        assert!(own_inner.take_unclaimed_calls.load(Ordering::Relaxed) >= 1);
        drop(remainder);
        drop(first);
        drop(change);
        assert_eq!(own_inner.held.load(Ordering::Relaxed), 0);
        assert_eq!(entry_tally.held(), 0);
    }

    /// Regression test (RTX 5090 NemoChonk V3 resident-bank stranding):
    /// when a single owner's claim includes both `<= 32 MiB` non-expert weights
    /// (~548 MiB) and large `> 32 MiB` dedicated weights (`token_embd`/`output`,
    /// 600 MiB each) under roomy spare (~680 MiB):
    /// 1. Shared blocks cap at `SHARED_BLOCK_CAP_BYTES` (`128 MiB`) rather than
    ///    doubling to `512 MiB` / `1 GiB` and stranding ~411 MiB of dead VRAM.
    /// 2. `Packing::stranded_bytes()` matches exact runtime `backed - used`
    ///    (never hiding unclamped shared-block tails behind `block.own || block.clamped`).
    #[test]
    fn shared_block_cap_prevents_oversized_dead_vram_and_matches_stranded_bytes() {
        struct ClaimedEntry {
            tally: seismic_memory::entry::Tally,
            claim: u64,
        }
        impl Entry for ClaimedEntry {
            fn store(&self) -> &seismic_topology::StoreIdentity {
                self.tally.store()
            }
            fn change(&self) -> Change {
                self.tally.change()
            }
            fn on_close(&self, closed: Box<dyn FnOnce() + Send>) {
                self.tally.on_close(closed)
            }
            fn closed(&self) -> bool {
                self.tally.closed()
            }
            fn take(
                &self,
                change: &Change,
                bytes: u64,
                wiring: Wiring,
            ) -> Result<(), seismic_memory::entry::Refused> {
                self.tally.take(change, bytes, wiring)
            }
            fn took(&self, change: &Change, bytes: u64, wiring: Wiring) {
                self.tally.took(change, bytes, wiring)
            }
            fn freed(&self, change: &Change, bytes: u64, wiring: Wiring) {
                self.tally.freed(change, bytes, wiring)
            }
            fn remaining_claim_bytes(&self) -> Option<u64> {
                Some(self.claim.saturating_sub(self.tally.held()))
            }
        }

        let g = 2 * MIB;
        // 68 x 8 MiB (544 MiB) + 4 MiB = 548 MiB small tensors, followed by
        // two 600 MiB dedicated tensors (e.g. token_embd + output).
        let mut sizes: Vec<u64> = vec![8 * MIB; 68];
        sizes.push(4 * MIB);
        sizes.push(600 * MIB);
        sizes.push(600 * MIB);
        let total_used: u64 = sizes.iter().sum();
        let spare: u64 = 680 * MIB;

        let identity = seismic_topology::StoreIdentity::HostRam;
        let own_tally = seismic_memory::entry::Tally::limited(identity.clone(), spare);
        let entry: Arc<dyn Entry> = Arc::new(ClaimedEntry {
            tally: seismic_memory::entry::Tally::limited(identity, total_used),
            claim: total_used,
        });
        let own: Arc<dyn Entry> = Arc::new(own_tally.clone());

        let mut blocks: Vec<(ReplayedBlock, seismic_memory::entry::CarvableCharge)> = Vec::new();
        let mut carved_handles = Vec::new();
        for &bytes in &sizes {
            let placed = blocks
                .iter()
                .enumerate()
                .filter(|(_, (b, _))| !b.own())
                .find_map(|(i, (b, _))| b.take(bytes, 256).map(|_| i));
            if let Some(i) = placed {
                carved_handles.push(blocks[i].1.carve(&entry, bytes));
                continue;
            }
            let largest = blocks
                .iter()
                .filter(|(b, _)| !b.own())
                .map(|(b, _)| b.bytes())
                .max();
            let (rem, first) = charge_block_for(
                &own.change(),
                &own,
                &entry,
                largest,
                BLOCK_CAP_BYTES,
                bytes,
                g,
            )
            .unwrap();
            let total = first.bytes() + rem.bytes();
            let own_block = takes_own_block(bytes, BLOCK_CAP_BYTES);
            if !own_block {
                assert!(
                    total <= SHARED_BLOCK_CAP_BYTES,
                    "shared block {total} must not exceed SHARED_BLOCK_CAP_BYTES ({SHARED_BLOCK_CAP_BYTES})"
                );
            }
            let (carvable, carved) = rem.into_carvable_with_first(first);
            let mut free = FreeRanges::new(total);
            free.take(bytes, 256).unwrap();
            blocks.push((
                ReplayedBlock {
                    owner: 0,
                    bytes: total,
                    own: own_block,
                    free: std::cell::RefCell::new(free),
                },
                carvable,
            ));
            carved_handles.push(carved);
        }
        let runtime_backed: u64 = blocks.iter().map(|(b, _)| b.bytes).sum();
        let runtime_stranded = runtime_backed - total_used;
        assert_eq!(own_tally.held(), runtime_stranded);
        // 64 + 128 + 128 + 128 + 128 = 576 MiB shared for 548 MiB small -> 28 MiB stranded
        // (down from 412 MiB under the old 512 MiB / 1 GiB doubling cap!).
        assert_eq!(runtime_stranded, 28 * MIB);

        let mut replay = Packing::new(BLOCK_CAP_BYTES, g, 256)
            .with_owner_claims([(0, total_used)])
            .with_spare_budget(spare);
        for &bytes in &sizes {
            replay.allocate_for_owner(0, bytes, 256).unwrap();
        }
        assert_eq!(replay.held_bytes(), runtime_backed);
        assert_eq!(replay.stranded_bytes(), runtime_stranded);

        drop(carved_handles);
        drop(blocks);
    }
}
