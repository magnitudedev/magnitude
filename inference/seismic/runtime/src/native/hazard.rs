//! The order a submission's launches need, derived from what each launch
//! reaches (`docs/seismic/execution/binding-and-workflows.md`, "Workflow
//! composition").
//!
//! A launch reaches byte ranges of allocations ([`Reach`]): each bound
//! buffer's view, and through a slab view's address table each backed slab
//! region, reading or writing them as the kernel's ABI declares. It depends
//! on an earlier launch when one of them writes bytes the other reaches
//! (read after write, write after read, write after write).
//!
//! A host port (`&host tensor`, `&host mut tensor`) is the host's access:
//! once it sees the launch, the host reads the tensor or rewrites it. The
//! device never writes a host port, but a launch whose host rewrites one is
//! ordered as its writer ([`abi::host_writes`]): it follows every earlier
//! launch that reaches those bytes, and every later one that reads them
//! follows it. A protocol the host serves while work runs is ordered by
//! these declarations alone.
//!
//! [`abi::host_writes`]: super::abi::host_writes
//!
//! A launch depends on exactly the earlier launches it conflicts with
//! ([`Order`]). [`schedule`] runs each launch at its dependency level:
//! every launch of a level completes before any launch of a later level
//! starts, and the launches of one level are independent. A launch's level
//! is one past the highest level of an earlier launch it depends on, so a
//! launch may run before earlier launches it does not depend on, never
//! before one it does. CUDA's graphs keep stream order. Timeline operations
//! bound the reordering: no launch crosses one.

use super::Dispatch;
use super::DispatchList;
use crate::api::tensor::{Records, SlabReach};
use crate::storage::Allocation;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

/// One scheduled launch inside a timeline-free segment (for Vulkan ASAP
/// barrier scheduling, [`schedule_calls`]).
#[cfg(any(test, not(target_os = "macos")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LevelLaunch {
    /// Call offset relative to `calls.start` in the [`DispatchList`], so a
    /// cached graph's schedule is independent of where its segment lies in a
    /// later submission.
    pub(crate) offset: usize,
    /// Launch ordinal within the dispatch.
    pub(crate) ordinal: usize,
    /// Whether a compute memory barrier must precede this launch (true for
    /// the first launch of every level after the first).
    pub(crate) barrier: bool,
}

/// Order the encoded non-empty launches of `calls` into ASAP hazard levels,
/// breaking at `marks` (sorted call indices inside `calls` that no launch may
/// cross). Returns the scheduled launches (with offsets relative to
/// `calls.start`) and each mark's position in that sequence (the number of
/// scheduled launches preceding the mark).
#[cfg(any(test, not(target_os = "macos")))]
pub(crate) fn schedule_calls(
    list: &impl DispatchList,
    calls: Range<usize>,
    encoded: &[Vec<bool>],
    marks: &[usize],
) -> (Vec<LevelLaunch>, Vec<usize>) {
    let base = calls.start;
    let mut out = Vec::new();
    let mut mark_positions = Vec::with_capacity(marks.len());
    let mut order = Order::default();
    let mut segment: Vec<(usize, usize, usize)> = Vec::new();
    let mut buffers = Vec::new();
    let mut reaches = Vec::new();
    let mut accesses = Vec::new();
    let mut held = marks.iter().copied().peekable();

    let flush = |segment: &mut Vec<(usize, usize, usize)>, out: &mut Vec<LevelLaunch>| {
        segment.sort_by_key(|(level, ..)| *level);
        for level in segment.chunk_by(|first, second| first.0 == second.0) {
            for (pos, &(_, offset, ordinal)) in level.iter().enumerate() {
                let barrier = pos == 0 && !out.is_empty();
                out.push(LevelLaunch { offset, ordinal, barrier });
            }
        }
        segment.clear();
    };

    for index in calls {
        if held.peek() == Some(&index) {
            flush(&mut segment, &mut out);
            order = Order::default();
            while held.next_if_eq(&index).is_some() {
                mark_positions.push(out.len());
            }
        }
        buffers.clear();
        let dispatch = list.dispatch(index, &mut buffers);
        reaches.clear();
        list.reaches(index, &mut reaches);
        accesses.clear();
        dispatch_accesses(&dispatch, &reaches, &mut accesses);
        let repeat_first = dispatch
            .kernel
            .abi
            .repeat
            .as_ref()
            .filter(|_| dispatch.rounds > 1)
            .map(|repeat| repeat.first);
        for ordinal in dispatch.kernel.abi.dispatch_order(dispatch.rounds) {
            let Some(launch) = dispatch.launches[ordinal]
                .filter(|launch| encoded[index][ordinal] && !launch.is_empty())
            else {
                continue;
            };
            let alone = launch.barrier.is_some() || repeat_first == Some(ordinal);
            segment.push((order.place_next(&accesses, alone), index - base, ordinal));
        }
    }
    flush(&mut segment, &mut out);
    (out, mark_positions)
}

/// One step of encoding a submission ([`schedule`]).
#[cfg(any(test, target_os = "macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scheduled {
    /// The timeline operations at a boundary (before dispatch `.0`, or after
    /// the last).
    Timelines(usize),
    /// The next `.0` launches form a level.
    Level(usize),
    /// Launch `ordinal` of dispatch `index`.
    Launch { index: usize, ordinal: usize },
}

/// `list`'s launches repeated `repetitions` times, ordered for encoding:
/// between timeline operations, the launches by level, each level in
/// submission order. Launches that do no device work (inactive, or an empty
/// grid) are left out.
#[cfg(any(test, target_os = "macos"))]
pub(crate) fn schedule(list: &impl DispatchList, repetitions: usize) -> Vec<Scheduled> {
    let mut schedule = Vec::new();
    let mut order = Order::default();
    // The open segment's launches: (level, index, ordinal), in submission
    // order.
    let mut segment = Vec::new();
    let mut buffers = Vec::new();
    let mut reaches = Vec::new();
    let mut accesses = Vec::new();
    for _ in 0..repetitions {
        for index in 0..=list.count() {
            if !list.timelines(index).is_empty() {
                order_segment(&mut segment, &mut schedule);
                order = Order::default();
                schedule.push(Scheduled::Timelines(index));
            }
            if index == list.count() {
                break;
            }
            buffers.clear();
            let dispatch = list.dispatch(index, &mut buffers);
            reaches.clear();
            list.reaches(index, &mut reaches);
            accesses.clear();
            dispatch_accesses(&dispatch, &reaches, &mut accesses);
            for ordinal in dispatch.kernel.abi.dispatch_order(dispatch.rounds) {
                if dispatch.launches[ordinal].is_none_or(|launch| launch.is_empty()) {
                    continue;
                }
                let alone = dispatch.launches[ordinal].is_some_and(|launch| launch.barrier.is_some());
                segment.push((order.place_next(&accesses, alone), index, ordinal));
            }
        }
    }
    order_segment(&mut segment, &mut schedule);
    schedule
}

/// The schedule of a sealed-plan submission, kept with the device's replays
/// (`graph_replays`): with its plans, what every dispatch reaches up to
/// where it lies ([`relative_placement`]) fixes it, so every submission of
/// those plans placed alike, wherever its storage lies, encodes one
/// schedule, and only a change in how its reaches meet derives levels
/// again. Deriving them costs a 64k decode step up to 1.2 ms of host time
/// on an M4 Pro, above the step's resolution.
#[cfg(any(test, target_os = "macos"))]
pub(crate) struct Schedule(pub(crate) Vec<Scheduled>);

#[cfg(any(test, target_os = "macos"))]
impl super::graph_replays::RecordedGraph for Schedule {
    /// One graph, of host data alone: Metal records no launch into device
    /// memory (`GraphCost::None`), so only the schedules' count is bounded.
    fn census(&self) -> seismic_native_target::graph_cost::GraphCensus {
        seismic_native_target::graph_cost::GraphCensus { graphs: 1, ..Default::default() }
    }
    fn idle(&self) -> Result<bool, crate::api::CallError> {
        Ok(true)
    }
    /// A schedule binds nothing, so one serves every run of its shape.
    fn updates_in_flight() -> bool {
        seismic_lang::registry::BackendName::Metal.graphs_update_in_flight()
    }
}

/// Reusable scratch buffers for computing [`relative_placement_with`] and
/// [`schedule_key`] without per-step heap allocations.
#[derive(Default)]
pub(crate) struct PlacementScratch {
    first: HashMap<u64, (u64, u64)>,
    reaches: Vec<Reach>,
}

/// What fixes the order of `calls` of `list` beside their sealed plans:
/// every range each dispatch reaches, in dispatch order, as its
/// allocation's place among the allocations reached before (first reached
/// first) and its offset from that allocation's first reach, with its
/// bytes, streamed into a 256-bit digest so the key is fixed-size regardless
/// of slab count. Two placements alike in these words meet alike: each
/// allocation's reaches are the other's moved by one distance, and reaches
/// of different allocations never meet, so every dependency of one is the
/// other's ([`Order`]). A slab view's reaches name the slabs its table
/// backs.
pub(crate) fn relative_placement_with(
    scratch: &mut PlacementScratch,
    list: &impl DispatchList,
    calls: Range<usize>,
) -> [u64; 4] {
    scratch.first.clear();
    let mut digest = Sha256::new();
    let mut buf = [0u8; 32];
    for index in calls {
        scratch.reaches.clear();
        list.reaches(index, &mut scratch.reaches);
        digest.update((scratch.reaches.len() as u64).to_le_bytes());
        for reach in &scratch.reaches {
            let places = scratch.first.len() as u64;
            let (place, origin) = *scratch.first.entry(reach.allocation).or_insert((places, reach.offset));
            // Two's complement: a reach before the allocation's first lies
            // at a distance below it.
            buf[0..8].copy_from_slice(&place.to_le_bytes());
            buf[8..16].copy_from_slice(&reach.offset.wrapping_sub(origin).to_le_bytes());
            buf[16..24].copy_from_slice(&reach.bytes.to_le_bytes());
            buf[24..32].copy_from_slice(&(reach.through as u64).to_le_bytes());
            digest.update(buf);
        }
    }
    if scratch.first.capacity() > 4096 {
        scratch.first.clear();
        scratch.first.shrink_to(1024);
    }
    let hash: [u8; 32] = digest.finalize().into();
    [
        u64::from_le_bytes(hash[0..8].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[8..16].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[16..24].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[24..32].try_into().expect("8 bytes")),
    ]
}

#[cfg(test)]
pub(crate) fn relative_placement(list: &impl DispatchList, calls: Range<usize>) -> [u64; 4] {
    relative_placement_with(&mut PlacementScratch::default(), list, calls)
}

/// Fixed-size cache key for a Metal sealed-plan submission's schedule:
/// its first plan id followed by a 256-bit digest of all plan ids,
/// repetition count, and relative placement.
#[cfg(any(test, target_os = "macos"))]
pub(crate) fn schedule_key(
    scratch: &mut PlacementScratch,
    runs: &[super::PlanRun],
    repetitions: usize,
    list: &impl DispatchList,
) -> [u64; 5] {
    let placement = relative_placement_with(scratch, list, 0..list.count());
    let mut digest = Sha256::new();
    digest.update((runs.len() as u64).to_le_bytes());
    for run in runs {
        digest.update(run.plan.to_le_bytes());
    }
    digest.update((repetitions as u64).to_le_bytes());
    for word in placement {
        digest.update(word.to_le_bytes());
    }
    let hash: [u8; 32] = digest.finalize().into();
    [
        runs.first().map_or(0, |run| run.plan),
        u64::from_le_bytes(hash[0..8].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[8..16].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[16..24].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[24..32].try_into().expect("8 bytes")),
    ]
}

/// Append `segment`'s launches to `schedule` level by level, each level in
/// submission order, and empty it.
#[cfg(any(test, target_os = "macos"))]
fn order_segment(segment: &mut Vec<(usize, usize, usize)>, schedule: &mut Vec<Scheduled>) {
    // Stable: a level keeps submission order.
    segment.sort_by_key(|(level, ..)| *level);
    for level in segment.chunk_by(|first, second| first.0 == second.0) {
        schedule.push(Scheduled::Level(level.len()));
        schedule.extend(
            level
                .iter()
                .map(|&(_, index, ordinal)| Scheduled::Launch { index, ordinal }),
        );
    }
    segment.clear();
}

/// How a launch reaches bytes through one of its buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Through {
    /// The bound view itself.
    Binding,
    /// A slab view's address-table entries, its native binding, which the
    /// launch only reads.
    Table,
    /// A backed slab region, or a record port's records, reached by the
    /// addresses its table holds.
    Slab,
}

impl SlabReach {
    /// The reaches of buffer `buffer`, bound to this slab view's bytes
    /// `[offset, offset + bytes)` through its table, whose entry 0 is at
    /// `table_offset` of `table`, into `reaches`: the entries of the slots
    /// holding them, and the slab bytes that hold them
    /// ([`SlabReach::bytes`]).
    pub(crate) fn extend(
        &self,
        buffer: usize,
        table: &Allocation,
        table_offset: u64,
        offset: u64,
        bytes: u64,
        reaches: &mut Vec<Reach>,
    ) {
        use seismic_lang::registry::record_table_entry;
        let slots = self.slots(offset, bytes);
        reaches.push(Reach {
            buffer,
            allocation: table.identity(),
            offset: table_offset + record_table_entry(slots.start as u64),
            bytes: record_table_entry(slots.len() as u64),
            through: Through::Table,
        });
        reaches.extend(self.bytes(offset, bytes).map(|(allocation, range)| Reach {
            buffer,
            allocation,
            offset: range.start,
            bytes: range.end - range.start,
            through: Through::Slab,
        }));
    }

    /// O(1) summary of [`Self::extend`] when no non-slab binding in the
    /// submission touches this view's pool access group (`table`):
    /// - 1 `Through::Table` reach for the address-table entries,
    /// - 0 or 1 exact physical `Through::Slab` reach for any leading lent
    ///   slots (which lie contiguously in their lender allocation, so plain
    ///   views or other slab views aliasing the lender order against them
    ///   exactly), and
    /// - 0 or 1 logical `Through::Slab` reach over the pool-backed suffix in
    ///   `self.logical_allocation`.
    pub(crate) fn extend_logical(
        &self,
        buffer: usize,
        table: &Allocation,
        table_offset: u64,
        offset: u64,
        bytes: u64,
        reaches: &mut Vec<Reach>,
    ) {
        if !self.aliased_groups.is_empty() {
            self.extend(buffer, table, table_offset, offset, bytes, reaches);
            return;
        }
        use seismic_lang::registry::record_table_entry;
        let slots = self.slots(offset, bytes);
        reaches.push(Reach {
            buffer,
            allocation: table.identity(),
            offset: table_offset + record_table_entry(slots.start as u64),
            bytes: record_table_entry(slots.len() as u64),
            through: Through::Table,
        });
        let end = offset + bytes;
        let pool_start = match self.lent_region {
            Some((lender_id, lender_base, lent_bytes)) => {
                let lent_end = end.min(lent_bytes);
                if offset < lent_end {
                    reaches.push(Reach {
                        buffer,
                        allocation: lender_id,
                        offset: lender_base + offset,
                        bytes: lent_end - offset,
                        through: Through::Slab,
                    });
                }
                offset.max(lent_bytes)
            }
            None => offset,
        };
        if pool_start < end {
            let pool_slots = self.slots(pool_start, end - pool_start);
            if self.any_backed(pool_slots) {
                reaches.push(Reach {
                    buffer,
                    allocation: self.logical_allocation,
                    offset: self.first_slot as u64 * self.slab_bytes + pool_start,
                    bytes: end - pool_start,
                    through: Through::Slab,
                });
            }
        }
    }

    /// The reaches of the whole view, as [`Self::extend`].
    pub(crate) fn extend_whole(&self, buffer: usize, table: &Allocation, table_offset: u64, reaches: &mut Vec<Reach>) {
        self.extend(buffer, table, table_offset, 0, self.slot_count as u64 * self.slab_bytes, reaches);
    }
}

impl Records {
    /// The reach of buffer `buffer`, bound to the table entries of records
    /// `[first, first + count)` of this view, which lie in storage of their
    /// own (a slab view's lie wherever its slabs do: its [`SlabReach`]): the
    /// bytes the records span, reached by their addresses. The entries
    /// themselves order nothing: device work only reads a record table (the
    /// host writes it).
    pub(crate) fn extend(
        &self,
        buffer: usize,
        first: u64,
        count: u64,
        reaches: &mut Vec<Reach>,
    ) {
        let (storage, start) = self
            .storage
            .as_ref()
            .expect("a slab view's records are reached through its slab reach");
        reaches.push(Reach {
            buffer,
            allocation: storage.identity(),
            offset: start + first * self.record,
            bytes: count * self.record,
            through: Through::Slab,
        });
    }
}

/// Bytes one launch reaches through its buffer `buffer` (ABI order).
#[derive(Clone, Copy)]
pub(crate) struct Reach {
    pub(crate) buffer: usize,
    /// [`Allocation::identity`].
    pub(crate) allocation: u64,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
    pub(crate) through: Through,
}

/// What one launch reaches of one allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Access {
    /// [`Allocation::identity`].
    allocation: u64,
    bytes: Range<u64>,
    write: bool,
}

impl Access {
    pub(crate) fn of(allocation: u64, offset: u64, bytes: u64, write: bool) -> Self {
        Self {
            allocation,
            bytes: offset..offset.checked_add(bytes).expect("a reached range's end fits u64"),
            write,
        }
    }
}

/// What every launch of `dispatch` reaches, into `accesses`: its `reaches`,
/// written as the kernel's ABI writes their buffers or its host rewrites
/// them, and its scalar-result slots when the kernel publishes scalars.
///
/// Its reaches are the bytes it binds (a slab view's, those its site
/// binds), never the whole view; binding refuses any two of them with a
/// written side that share a byte ([`exclusive_pairs`]).
///
/// [`exclusive_pairs`]: crate::api::tensor::exclusive_pairs
/// Convert `reaches` of `kernel` into read/write [`Access`] entries, including
/// any scalar-result slot write. Single owner shared by live dispatch analysis
/// (`dispatch_accesses`) and static layout DAG topology hashing.
pub(crate) fn kernel_accesses(
    kernel: &super::NativePrepared,
    reaches: &[Reach],
    accesses: &mut Vec<Access>,
) {
    accesses.extend(reaches.iter().map(|reach| {
        let write = kernel.writes(reach.buffer) && reach.through != Through::Table;
        Access::of(reach.allocation, reach.offset, reach.bytes, write)
    }));
    if let Some(scalars) = &kernel.scalars {
        accesses.push(Access::of(scalars.slots.identity(), 0, scalars.bytes(), true));
    }
}

pub(crate) fn dispatch_accesses(
    dispatch: &Dispatch<'_>,
    reaches: &[Reach],
    accesses: &mut Vec<Access>,
) {
    kernel_accesses(dispatch.kernel, reaches, accesses);
}

/// Disjoint non-empty half-open byte intervals `[start, end)` mapped to their
/// maximum launch level (`start -> (end, level)`), supporting O(log K) overlap
/// queries and updates across large slab views instead of O(N) linear scans.
#[derive(Default)]
struct IntervalLevels {
    intervals: BTreeMap<u64, (u64, usize)>,
}

impl IntervalLevels {
    /// Maximum level among all stored intervals meeting `range`.
    fn max_overlap(&self, range: &Range<u64>) -> Option<usize> {
        if range.is_empty() || self.intervals.is_empty() {
            return None;
        }
        let mut best = None;
        if let Some((_, &(end, level))) = self.intervals.range(..range.start).next_back() {
            if end > range.start {
                best = Some(level);
            }
        }
        for (_, &(_, level)) in self.intervals.range(range.start..range.end) {
            best = Some(best.map_or(level, |b| b.max(level)));
        }
        best
    }

    /// True if any stored interval overlapping `range` holds `target`.
    fn overlaps_value(&self, range: &Range<u64>, target: usize) -> bool {
        if range.is_empty() || self.intervals.is_empty() {
            return false;
        }
        if let Some((_, &(end, value))) = self.intervals.range(..range.start).next_back() {
            if end > range.start && value == target {
                return true;
            }
        }
        self.intervals
            .range(range.start..range.end)
            .any(|(_, &(_, value))| value == target)
    }

    /// Append every stored value whose interval meets `range` into `into`.
    fn collect_overlap(&self, range: &Range<u64>, into: &mut Vec<usize>) {
        if range.is_empty() || self.intervals.is_empty() {
            return;
        }
        if let Some((_, &(end, value))) = self.intervals.range(..range.start).next_back() {
            if end > range.start {
                into.push(value);
            }
        }
        for (_, &(_, value)) in self.intervals.range(range.start..range.end) {
            into.push(value);
        }
    }

    /// Remove `range` from the stored intervals, splitting any interval that
    /// extends past either end.
    fn clear(&mut self, range: &Range<u64>) {
        if range.is_empty() || self.intervals.is_empty() {
            return;
        }
        let mut suffix = None;
        if let Some((&start, &(end, level))) = self.intervals.range(..range.start).next_back() {
            if end > range.start {
                self.intervals.insert(start, (range.start, level));
                if end > range.end {
                    suffix = Some((range.end, end, level));
                }
            }
        }
        let keys: Vec<u64> = self
            .intervals
            .range(range.start..range.end)
            .map(|(&k, _)| k)
            .collect();
        for key in keys {
            let (end, level) = self.intervals.remove(&key).expect("key from range");
            if end > range.end {
                suffix = Some((range.end, end, level));
            }
        }
        if let Some((s, e, level)) = suffix {
            self.intervals.insert(s, (e, level));
        }
    }

    /// Replace `range` with `level` (for a write, which supersedes every
    /// earlier access to those bytes).
    fn set(&mut self, range: Range<u64>, level: usize) {
        if range.is_empty() {
            return;
        }
        if let Some(entry) = self.intervals.get_mut(&range.start) {
            if entry.0 == range.end {
                entry.1 = level;
                return;
            }
        }
        self.clear(&range);
        self.intervals.insert(range.start, (range.end, level));
    }

    /// Raise every byte in `range` to at least `level` (for a read, preserving
    /// higher levels on any sub-range already read at a deeper level).
    fn raise(&mut self, range: Range<u64>, level: usize) {
        if range.is_empty() {
            return;
        }
        if let Some(entry) = self.intervals.get_mut(&range.start) {
            if entry.0 == range.end {
                entry.1 = entry.1.max(level);
                return;
            }
        }
        let mut overlapping = Vec::new();
        if let Some((&start, &(end, old))) = self.intervals.range(..range.start).next_back() {
            if end > range.start {
                overlapping.push((start, end, old));
            }
        }
        for (&start, &(end, old)) in self.intervals.range(range.start..range.end) {
            overlapping.push((start, end, old));
        }
        if overlapping.is_empty() {
            self.intervals.insert(range.start, (range.end, level));
            return;
        }
        if overlapping.len() == 1
            && overlapping[0].0 <= range.start
            && overlapping[0].1 >= range.end
            && overlapping[0].2 >= level
        {
            return;
        }
        for &(start, _, _) in &overlapping {
            self.intervals.remove(&start);
        }
        let mut cursor = range.start;
        for (start, end, old) in overlapping {
            if start < range.start {
                self.intervals.insert(start, (range.start, old));
            }
            let ov_start = start.max(range.start);
            let ov_end = end.min(range.end);
            if cursor < ov_start {
                self.intervals.insert(cursor, (ov_start, level));
            }
            self.intervals.insert(ov_start, (ov_end, old.max(level)));
            cursor = ov_end;
            if end > range.end {
                self.intervals.insert(range.end, (end, old));
            }
        }
        if cursor < range.end {
            self.intervals.insert(cursor, (range.end, level));
        }
    }
}

/// The ranges of one allocation earlier launches of the segment reached that
/// a later launch can still depend on. A later read depends on the writes
/// it meets; a later write on the reads and writes. A write supersedes every
/// earlier read and write of its bytes.
#[derive(Default)]
struct Allocated {
    reads: IntervalLevels,
    writes: IntervalLevels,
}

/// The levels of one segment's launches, in submission order ([`schedule`]).
#[derive(Default)]
pub(crate) struct Order {
    reached: HashMap<u64, Allocated>,
    /// One past the highest level placed.
    top: usize,
    /// The lowest level a later launch may take: one past the last resident
    /// launch's.
    floor: usize,
}

impl Order {
    /// Place the next launch, which reaches `accesses`: its level, one past
    /// the highest of its conflicting earlier launches' (0 with none), and
    /// past the last resident launch's. An `alone` (resident) launch takes a
    /// level above every placed one, and no later launch shares it.
    pub(crate) fn place_next(&mut self, accesses: &[Access], alone: bool) -> usize {
        let mut needed = 0usize;
        for access in accesses {
            let Some(allocated) = self.reached.get(&access.allocation) else {
                continue;
            };
            if let Some(level) = allocated.writes.max_overlap(&access.bytes) {
                needed = needed.max(level + 1);
            }
            if access.write {
                if let Some(level) = allocated.reads.max_overlap(&access.bytes) {
                    needed = needed.max(level + 1);
                }
            }
        }
        let level = if alone { needed.max(self.top) } else { needed.max(self.floor) };
        if alone {
            self.floor = level + 1;
        }
        self.top = self.top.max(level + 1);
        for access in accesses {
            let allocated = self.reached.entry(access.allocation).or_default();
            if access.write {
                allocated.reads.clear(&access.bytes);
                allocated.writes.set(access.bytes.clone(), level);
            } else {
                allocated.reads.raise(access.bytes.clone(), level);
            }
        }
        level
    }
}

/// Disjoint non-empty half-open byte intervals `[start, end)` mapped to the
/// set of concurrent reader node indices since the last write to those bytes.
#[derive(Default)]
struct IntervalNodes {
    intervals: BTreeMap<u64, (u64, Vec<usize>)>,
}

impl IntervalNodes {
    /// True if any stored interval overlapping `range` contains `target`.
    fn overlaps_node(&self, range: &Range<u64>, target: usize) -> bool {
        if range.is_empty() || self.intervals.is_empty() {
            return false;
        }
        if let Some((_, (end, nodes))) = self.intervals.range(..range.start).next_back() {
            if *end > range.start && nodes.contains(&target) {
                return true;
            }
        }
        self.intervals
            .range(range.start..range.end)
            .any(|(_, (_, nodes))| nodes.contains(&target))
    }

    /// Append every reader node index whose interval meets `range` into `into`.
    fn collect_overlap(&self, range: &Range<u64>, into: &mut Vec<usize>) {
        if range.is_empty() || self.intervals.is_empty() {
            return;
        }
        if let Some((_, (end, nodes))) = self.intervals.range(..range.start).next_back() {
            if *end > range.start {
                into.extend_from_slice(nodes);
            }
        }
        for (_, (_, nodes)) in self.intervals.range(range.start..range.end) {
            into.extend_from_slice(nodes);
        }
    }

    /// Remove `range` from the stored intervals, splitting any interval that
    /// extends past either end.
    fn clear(&mut self, range: &Range<u64>) {
        if range.is_empty() || self.intervals.is_empty() {
            return;
        }
        let mut suffix = None;
        if let Some((&start, (end, nodes))) = self.intervals.range(..range.start).next_back() {
            if *end > range.start {
                let end = *end;
                let nodes = nodes.clone();
                if end > range.end {
                    suffix = Some((range.end, end, nodes.clone()));
                }
                self.intervals.insert(start, (range.start, nodes));
            }
        }
        let keys: Vec<u64> = self
            .intervals
            .range(range.start..range.end)
            .map(|(&k, _)| k)
            .collect();
        for key in keys {
            let (end, nodes) = self.intervals.remove(&key).expect("key from range");
            if end > range.end {
                suffix = Some((range.end, end, nodes));
            }
        }
        if let Some((s, e, nodes)) = suffix {
            self.intervals.insert(s, (e, nodes));
        }
    }

    /// Record `node` as a concurrent reader of every byte in `range`.
    fn add(&mut self, range: Range<u64>, node: usize) {
        if range.is_empty() {
            return;
        }
        if let Some((end, nodes)) = self.intervals.get_mut(&range.start) {
            if *end == range.end {
                if nodes.last() != Some(&node) && !nodes.contains(&node) {
                    nodes.push(node);
                }
                return;
            }
        }
        let mut overlapping = Vec::new();
        if let Some((&start, (end, nodes))) = self.intervals.range(..range.start).next_back() {
            if *end > range.start {
                overlapping.push((start, *end, nodes.clone()));
            }
        }
        for (&start, (end, nodes)) in self.intervals.range(range.start..range.end) {
            overlapping.push((start, *end, nodes.clone()));
        }
        if overlapping.is_empty() {
            self.intervals.insert(range.start, (range.end, vec![node]));
            return;
        }
        for &(start, _, _) in &overlapping {
            self.intervals.remove(&start);
        }
        let mut cursor = range.start;
        for (start, end, mut old) in overlapping {
            if start < range.start {
                self.intervals.insert(start, (range.start, old.clone()));
            }
            let ov_start = start.max(range.start);
            let ov_end = end.min(range.end);
            if cursor < ov_start {
                self.intervals.insert(cursor, (ov_start, vec![node]));
            }
            if end > range.end {
                self.intervals.insert(range.end, (end, old.clone()));
            }
            if old.last() != Some(&node) && !old.contains(&node) {
                old.push(node);
            }
            self.intervals.insert(ov_start, (ov_end, old));
            cursor = ov_end;
        }
        if cursor < range.end {
            self.intervals.insert(cursor, (range.end, vec![node]));
        }
    }
}

#[derive(Default)]
struct DagAllocated {
    reads: IntervalNodes,
    writes: IntervalLevels,
}

/// Exact transitively-reduced buffer-hazard DAG of one segment's launches
/// (for CUDA graphs, where `DirectGraphBuilder::launch` accepts arbitrary
/// `after: &[usize]` predecessor edges).
#[derive(Default)]
pub(crate) struct DagOrder {
    reached: HashMap<u64, DagAllocated>,
    /// Current sink node indices in the open segment (no outgoing edges yet).
    sinks: Vec<usize>,
    /// Most recent `alone` (resident/barrier) node in the open segment.
    floor: Option<usize>,
    /// Node index of the first node placed in the open segment.
    segment_base: usize,
    /// Per-node transitive ancestor bitsets (indexed by `node - segment_base`).
    ancestors: Vec<Vec<u64>>,
}

impl DagOrder {
    /// Reset hazard state at a timeline or mark barrier before `next_node`.
    pub(crate) fn reset(&mut self, next_node: usize) {
        self.reached.clear();
        self.sinks.clear();
        self.floor = None;
        self.segment_base = next_node;
        self.ancestors.clear();
    }

    /// Place `node` (which must be `segment_base + placed_in_segment`), writing
    /// its minimal transitively-reduced predecessor node indices into `after`.
    ///
    /// - RAW: depends on the latest writer of any overlapping byte range.
    /// - WAR: depends on every concurrent reader since the last write.
    /// - WAW: depends on the latest writer of any overlapping byte range.
    /// - `alone`: depends on every current sink; clears prior reaches and
    ///   becomes the floor for subsequent launches without data predecessors.
    /// Returns true iff `accesses` has at least one RAW dependency on `pred`
    /// (`pred` wrote a byte range that `accesses` reads) AND zero WAR or WAW
    /// hazards against `pred` (`accesses` does not write any byte range that
    /// `pred` read or wrote). Must be called BEFORE `record_accesses`.
    fn is_pure_raw_pdl_edge(&self, pred: usize, accesses: &[Access]) -> bool {
        let mut has_raw = false;
        for access in accesses {
            let Some(allocated) = self.reached.get(&access.allocation) else {
                continue;
            };
            if access.write {
                if allocated.reads.overlaps_node(&access.bytes, pred)
                    || allocated.writes.overlaps_value(&access.bytes, pred)
                {
                    return false;
                }
            } else if allocated.writes.overlaps_value(&access.bytes, pred) {
                has_raw = true;
            }
        }
        has_raw
    }

    pub(crate) fn place_next(
        &mut self,
        node: usize,
        accesses: &[Access],
        alone: bool,
        after: &mut Vec<usize>,
    ) -> bool {
        debug_assert_eq!(
            node,
            self.segment_base + self.ancestors.len(),
            "DagOrder nodes in a segment are placed sequentially"
        );
        after.clear();
        let pure_raw_pdl;
        if alone {
            after.extend_from_slice(&self.sinks);
            after.sort_unstable();
            self.reached.clear();
            self.floor = Some(node);
            self.sinks.clear();
            self.sinks.push(node);
            pure_raw_pdl = false;
        } else {
            self.collect_hazard_after(accesses, self.floor, self.segment_base, after);
            pure_raw_pdl = after.len() == 1 && self.is_pure_raw_pdl_edge(after[0], accesses);
            self.sinks.retain(|s| !after.contains(s));
            self.sinks.push(node);
            self.record_accesses(node, accesses);
        }
        self.push_ancestors(node, after);
        pure_raw_pdl
    }

    /// Place `node` in a multi-lane DAG where RAW/WAR/WAW hazards are tracked
    /// globally across shared mutable allocations while `alone` barriers
    /// (`scope_floor` / `scope_sinks`) remain scoped strictly to the owning run
    /// so independent lanes never inherit false cross-lane barriers.
    /// Returns whether `after` is a single pure RAW edge eligible for PDL.
    pub(crate) fn place_next_scoped(
        &mut self,
        node: usize,
        accesses: &[Access],
        alone: bool,
        scope_base: usize,
        scope_floor: &mut Option<usize>,
        scope_sinks: &mut Vec<usize>,
        after: &mut Vec<usize>,
    ) -> bool {
        debug_assert_eq!(
            node,
            self.segment_base + self.ancestors.len(),
            "DagOrder nodes in a segment are placed sequentially"
        );
        after.clear();
        self.collect_hazard_after(accesses, None, scope_base, after);
        let pure_raw_pdl;
        if alone {
            after.extend_from_slice(scope_sinks);
            self.sort_and_reduce_after(after);
            *scope_floor = Some(node);
            scope_sinks.clear();
            scope_sinks.push(node);
            self.sinks.retain(|s| !after.contains(s));
            self.sinks.push(node);
            pure_raw_pdl = false;
        } else {
            if let Some(floor) = *scope_floor {
                if !after.iter().any(|&p| p >= scope_base) && !after.contains(&floor) {
                    after.push(floor);
                    self.sort_and_reduce_after(after);
                }
            }
            pure_raw_pdl = after.len() == 1 && self.is_pure_raw_pdl_edge(after[0], accesses);
            scope_sinks.retain(|s| !after.contains(s));
            scope_sinks.push(node);
            self.sinks.retain(|s| !after.contains(s));
            self.sinks.push(node);
        }
        self.record_accesses(node, accesses);
        self.push_ancestors(node, after);
        pure_raw_pdl
    }

    fn collect_hazard_after(
        &self,
        accesses: &[Access],
        floor: Option<usize>,
        _scope_base: usize,
        after: &mut Vec<usize>,
    ) {
        for access in accesses {
            let Some(allocated) = self.reached.get(&access.allocation) else {
                continue;
            };
            allocated.writes.collect_overlap(&access.bytes, after);
            if access.write {
                allocated.reads.collect_overlap(&access.bytes, after);
            }
        }
        self.sort_and_reduce_after(after);
        if after.is_empty() {
            if let Some(floor) = floor {
                after.push(floor);
            }
        }
    }

    fn sort_and_reduce_after(&self, after: &mut Vec<usize>) {
        after.sort_unstable();
        after.dedup();
        // Transitive reduction: drop `p` if any later predecessor `q > p`
        // already has `p` as a transitive ancestor. This keeps minimal
        // edges and preserves single-predecessor PDL chains.
        if after.len() > 1 {
            let base = self.segment_base;
            let mut reduced = Vec::with_capacity(after.len());
            for (i, &p) in after.iter().enumerate() {
                let p_rel = p - base;
                let p_word = p_rel / 64;
                let p_bit = 1u64 << (p_rel % 64);
                let covered = after[i + 1..].iter().any(|&q| {
                    let anc = &self.ancestors[q - base];
                    anc.get(p_word).is_some_and(|&w| w & p_bit != 0)
                });
                if !covered {
                    reduced.push(p);
                }
            }
            *after = reduced;
        }
    }

    fn record_accesses(&mut self, node: usize, accesses: &[Access]) {
        for access in accesses {
            let allocated = self.reached.entry(access.allocation).or_default();
            if access.write {
                allocated.reads.clear(&access.bytes);
                allocated.writes.set(access.bytes.clone(), node);
            } else {
                allocated.reads.add(access.bytes.clone(), node);
            }
        }
    }

    fn push_ancestors(&mut self, node: usize, after: &[usize]) {
        let rel = node - self.segment_base;
        let words = (rel + 64) / 64;
        let mut anc = vec![0u64; words];
        for &p in after {
            let p_rel = p - self.segment_base;
            anc[p_rel / 64] |= 1u64 << (p_rel % 64);
            for (dst, &src) in anc.iter_mut().zip(&self.ancestors[p_rel]) {
                *dst |= src;
            }
        }
        self.ancestors.push(anc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn access(allocation: u64, bytes: Range<u64>, write: bool) -> Access {
        Access {
            allocation,
            bytes,
            write,
        }
    }

    fn read(allocation: u64, bytes: Range<u64>) -> Access {
        access(allocation, bytes, false)
    }

    fn write(allocation: u64, bytes: Range<u64>) -> Access {
        access(allocation, bytes, true)
    }

    /// The level of each launch of `launches`, in submission order.
    fn levels(launches: &[Vec<Access>]) -> Vec<usize> {
        let mut order = Order::default();
        launches
            .iter()
            .map(|launch| order.place_next(launch, false))
            .collect()
    }

    /// Reference O(N^2) level computation for equivalence testing.
    fn naive_levels(launches: &[(Vec<Access>, bool)]) -> Vec<usize> {
        let mut placed: Vec<(usize, &[Access])> = Vec::new();
        let mut top = 0usize;
        let mut floor = 0usize;
        let mut out = Vec::with_capacity(launches.len());
        for (accesses, alone) in launches {
            let mut needed = 0usize;
            for &(prev_level, prev_accesses) in &placed {
                let conflicts = accesses.iter().any(|a| {
                    prev_accesses.iter().any(|b| {
                        a.allocation == b.allocation
                            && (a.write || b.write)
                            && crate::api::tensor::meet(&a.bytes, &b.bytes)
                    })
                });
                if conflicts {
                    needed = needed.max(prev_level + 1);
                }
            }
            let level = if *alone { needed.max(top) } else { needed.max(floor) };
            if *alone {
                floor = level + 1;
            }
            top = top.max(level + 1);
            placed.push((level, accesses));
            out.push(level);
        }
        out
    }

    /// A resident launch shares its level with no launch, earlier or
    /// later, though none of them depends on another.
    #[test]
    fn a_resident_launch_is_alone_in_its_level() {
        let mut order = Order::default();
        let placed = [(1, false), (2, true), (3, false), (4, false)]
            .map(|(allocation, alone)| order.place_next(&[write(allocation, 0..64)], alone));
        assert_eq!(placed, [0, 1, 2, 2]);
    }

    #[test]
    fn a_launch_follows_the_writes_it_reads() {
        assert_eq!(
            levels(&[vec![write(1, 0..64)], vec![read(1, 0..64), write(2, 0..64)]]),
            [0, 1]
        );
    }

    #[test]
    fn a_write_follows_earlier_reads_and_writes() {
        // Write after read.
        assert_eq!(levels(&[vec![read(1, 0..64)], vec![write(1, 0..64)]]), [0, 1]);
        // Write after write.
        assert_eq!(levels(&[vec![write(1, 0..64)], vec![write(1, 0..64)]]), [0, 1]);
    }

    #[test]
    fn reads_of_one_storage_share_a_level() {
        assert_eq!(
            levels(&[
                vec![read(1, 0..64), write(2, 0..64)],
                vec![read(1, 0..64), write(3, 0..64)],
            ]),
            [0, 0]
        );
    }

    #[test]
    fn disjoint_views_of_one_buffer_are_independent() {
        // Two results of one workspace arena, side by side: the ranges are
        // half open, so touching ends do not overlap.
        assert_eq!(
            levels(&[vec![write(1, 0..64)], vec![write(1, 64..128)], vec![read(1, 128..256)]]),
            [0, 0, 0]
        );
    }

    #[test]
    fn aliasing_views_of_one_buffer_conflict() {
        // A later result placed over an earlier one's bytes (liveness reuse
        // of one arena), and a narrower view inside a written one.
        assert_eq!(levels(&[vec![read(1, 0..64)], vec![write(1, 32..96)]]), [0, 1]);
        assert_eq!(levels(&[vec![write(1, 0..256)], vec![read(1, 100..101)]]), [0, 1]);
    }

    #[test]
    fn distinct_allocations_are_independent_at_equal_offsets() {
        assert_eq!(levels(&[vec![write(1, 0..64)], vec![write(2, 0..64)]]), [0, 0]);
    }

    #[test]
    fn slab_regions_conflict_only_where_their_bytes_meet() {
        // Slab storage 7 holds two slabs, [0, 4096) and [4096, 8192); a
        // slab view reaches table 6 (read) and both regions.
        let view = |write| {
            vec![
                read(6, 0..16),
                access(7, 0..4096, write),
                access(7, 4096..8192, write),
            ]
        };
        // A write into the second slab's view against a reader through the
        // table: real.
        assert_eq!(levels(&[view(false), vec![write(7, 5000..5100)]]), [0, 1]);
        // A writer through the table against another slab storage, and
        // against the table's other region entries: none.
        assert_eq!(
            levels(&[view(true), vec![write(8, 0..4096)], vec![read(6, 16..32)]]),
            [0, 0, 0]
        );
        // Two readers through one table: none.
        assert_eq!(levels(&[view(false), view(false)]), [0, 0]);
    }

    #[test]
    fn a_launch_rises_to_the_earliest_level_after_its_dependencies() {
        // A router (reads the residual, writes its choices), a fill that
        // reads them, then a shared expert that reads only the residual:
        // the shared expert runs beside the router, before the fill.
        assert_eq!(
            levels(&[
                vec![read(1, 0..64), write(2, 0..32)],
                vec![read(2, 0..32), write(3, 0..64)],
                vec![read(1, 0..64), write(4, 0..64)],
                // The expert product reads the fill's and the shared's.
                vec![read(3, 0..64), read(4, 0..64), write(5, 0..64)],
            ]),
            [0, 1, 0, 2]
        );
    }

    #[test]
    fn a_launch_follows_its_deepest_dependency() {
        // A chain of three, then a launch reading the chain's head and tail.
        assert_eq!(
            levels(&[
                vec![write(1, 0..8)],
                vec![read(1, 0..8), write(2, 0..8)],
                vec![read(2, 0..8), write(3, 0..8)],
                vec![read(1, 0..8), read(3, 0..8), write(4, 0..8)],
            ]),
            [0, 1, 2, 3]
        );
    }

    #[test]
    fn a_contained_later_access_decides_for_its_bytes() {
        // A write at level 1 over a read at level 0 of the same bytes: a
        // later write follows the level-1 write; reads of other bytes of
        // the first range still see the level-0 read only through a write.
        assert_eq!(
            levels(&[
                vec![read(1, 0..64), write(2, 0..8)],
                vec![read(2, 0..8), write(1, 0..32)],
                vec![write(1, 0..64)],
                vec![read(1, 40..48)],
            ]),
            [0, 1, 2, 3]
        );
        // A read at a higher level does not hide an earlier write from a
        // later read.
        assert_eq!(
            levels(&[
                vec![write(1, 0..64)],
                vec![write(9, 0..8)],
                vec![read(9, 0..8), read(1, 0..64)],
                vec![read(1, 0..64)],
            ]),
            [0, 0, 1, 1]
        );
    }

    /// `Order::place_next` matches the naive O(N^2) pairwise hazard oracle
    /// across overlapping reads, writes, partial sub-ranges, and resident
    /// barriers.
    #[test]
    fn interval_order_matches_naive_oracle() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for _ in 0..40 {
            let mut launches = Vec::new();
            for _ in 0..32 {
                let count = (next() % 5) as usize + 1;
                let mut accesses = Vec::with_capacity(count);
                for _ in 0..count {
                    let alloc = (next() % 3) + 1;
                    let start = (next() % 64) * 8;
                    let len = ((next() % 16) + 1) * 8;
                    let is_write = (next() % 4) == 0;
                    accesses.push(access(alloc, start..start + len, is_write));
                }
                let alone = (next() % 16) == 0;
                launches.push((accesses, alone));
            }
            let expected = naive_levels(&launches);
            let mut order = Order::default();
            let actual: Vec<usize> = launches
                .iter()
                .map(|(accesses, alone)| order.place_next(accesses, *alone))
                .collect();
            assert_eq!(actual, expected);
        }
    }

    /// Streamed MoE scale test: 48 layers each reading 413 expert slabs and
    /// reading/writing 49 table slabs in a single allocation completes in a
    /// few milliseconds (previously ~500 ms quadratic).
    #[test]
    fn large_slab_view_order_stays_linear_logarithmic() {
        let expert_reads: Vec<Access> = (0..413u64)
            .map(|s| read(1, s * 4096..(s + 1) * 4096))
            .collect();
        let table_writes: Vec<Access> = (0..49u64)
            .map(|s| write(2, s * 4096..(s + 1) * 4096))
            .collect();
        let table_reads: Vec<Access> = (0..49u64)
            .map(|s| read(2, s * 4096..(s + 1) * 4096))
            .collect();
        let mut order = Order::default();
        let start = std::time::Instant::now();
        for layer in 0..48usize {
            let l_write = order.place_next(&table_writes, false);
            let l_read = order.place_next(&table_reads, false);
            let l_expert = order.place_next(&expert_reads, false);
            assert_eq!(l_write, 2 * layer);
            assert_eq!(l_read, 2 * layer + 1);
            assert_eq!(l_expert, 0);
        }
        assert!(
            start.elapsed() < std::time::Duration::from_millis(250),
            "48-layer slab schedule took {:?}",
            start.elapsed(),
        );
    }

    #[test]
    fn a_launch_of_several_bindings_follows_through_any() {
        assert_eq!(
            levels(&[
                vec![read(1, 0..64), write(2, 0..64)],
                vec![read(3, 0..64), read(4, 0..64), read(2, 60..61), write(5, 0..8)],
            ]),
            [0, 1]
        );
    }

    /// A CPU kernel of one launch reading buffer 0 and writing buffer 1, its
    /// function never run: `schedule` reads only its ABI and launches.
    fn copy_kernel(device: &std::sync::Arc<crate::api::device::DeviceInner>) -> std::sync::Arc<super::super::NativePrepared> {
        use crate::native::{CpuLaunchVariants, CpuNativeKernels};
        static KERNELS: CpuNativeKernels = CpuNativeKernels {
            digest: "hazard-schedule-test",
            elements: &[],
            launches: &[CpuLaunchVariants {
                kernel: "copy",
                variants: &crate::native::cpu::UNRUN_VARIANTS,
            }],
        };
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "hazard-schedule.seismic".into(),
            text: "fn copy[N](x: &tensor[N] f32, y: &mut tensor[N] f32):\n    for i in 0..N:\n        y[i] = x[i]\n\nnative copy for cpu from \"copy.rs\":\n    static (N)\n    launch copy:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n".into(),
        }]))
        .unwrap();
        let kernel = super::super::NativePrepared::prepare(
            device,
            &module,
            module.entry_named("copy").unwrap(),
            seismic_lang::entry::ElementBindings::new(),
            seismic_lang::checked::NativeSpecialization::new().with_static("N", 8),
            Some(&KERNELS),
        )
        .unwrap();
        assert!(kernel.scalars.is_none());
        assert_eq!(kernel.buffer_writes, [false, true]);
        kernel
    }

    /// Calls of one kernel, each reading `(allocation, range)` and writing
    /// another, `None` for a call whose launch is inactive; timeline
    /// operations at the boundaries named.
    struct Calls<'a> {
        kernel: &'a super::super::NativePrepared,
        calls: Vec<Option<[(&'a Allocation, Range<u64>); 2]>>,
        timelines: HashMap<usize, Vec<super::super::timeline::TimelineOperation>>,
    }

    const ACTIVE: [Option<super::super::LaunchGeometry>; 1] = [Some(super::super::LaunchGeometry {
        groups: [1, 1, 1],
        grid: None,
        barrier: None,
        threads: [1, 1, 1],
        shared_bytes: 0,
    })];
    const INACTIVE: [Option<super::super::LaunchGeometry>; 1] = [None];

    impl DispatchList for Calls<'_> {
        fn count(&self) -> usize {
            self.calls.len()
        }
        fn dispatch<'s>(&'s self, index: usize, _: &mut Vec<(&'s Allocation, u64)>) -> Dispatch<'s> {
            Dispatch {
                kernel: self.kernel,
                words: &[],
                launches: if self.calls[index].is_some() { &ACTIVE } else { &INACTIVE },
                rounds: 1,
                representations: &[],
            }
        }
        fn reaches(&self, index: usize, reaches: &mut Vec<Reach>) {
            for (buffer, (allocation, range)) in self.calls[index].iter().flatten().enumerate() {
                reaches.push(Reach {
                    buffer,
                    allocation: allocation.identity(),
                    offset: range.start,
                    bytes: range.end - range.start,
                    through: Through::Binding,
                });
            }
        }
        fn encodes(&self, _: usize, _: usize) -> bool {
            true
        }
        fn runs(&self) -> Option<Vec<super::super::PlanRun>> {
            None
        }
        fn timelines(&self, boundary: usize) -> &[super::super::timeline::TimelineOperation] {
            self.timelines.get(&boundary).map_or(&[], Vec::as_slice)
        }
    }

    fn cpu_device() -> std::sync::Arc<crate::api::device::DeviceInner> {
        crate::devices::Devices::discover(&[])
            .unwrap()
            .open_backend(seismic_lang::registry::BackendName::Cpu)
            .unwrap()
    }

    fn launch(index: usize) -> Scheduled {
        Scheduled::Launch { index, ordinal: 0 }
    }

    /// A timeline operation begins a new segment whose levels start again:
    /// a launch after it that depends on one before it is not held behind
    /// independent launches after it, and none crosses it.
    #[test]
    fn a_timeline_boundary_starts_the_levels_again() {
        let device = cpu_device();
        let kernel = copy_kernel(&device);
        let storage = (0..4)
            .map(|_| crate::memory::Charges::tally(&device).allocate(64, 64).unwrap())
            .collect::<Vec<_>>();
        let [a, b, c, d] = [&*storage[0], &*storage[1], &*storage[2], &*storage[3]];
        let timeline = std::sync::Arc::new(super::super::timeline::TimelineInner::new(&device).unwrap());
        let wait = super::super::timeline::TimelineOperation {
            action: super::super::timeline::TimelineAction::Wait,
            timeline,
            value: 1,
        };
        let calls = Calls {
            kernel: &kernel,
            calls: vec![
                Some([(a, 0..64), (b, 0..64)]),
                // Reads what the first writes: level 1 of its segment.
                Some([(b, 0..64), (c, 0..64)]),
                // After the gate: reads what the second wrote, and an
                // independent call; both at level 0 of the new segment.
                Some([(c, 0..64), (d, 0..32)]),
                Some([(a, 0..64), (d, 32..64)]),
            ],
            timelines: HashMap::from([(2, vec![wait])]),
        };
        assert_eq!(
            schedule(&calls, 1),
            [
                Scheduled::Level(1),
                launch(0),
                Scheduled::Level(1),
                launch(1),
                Scheduled::Timelines(2),
                Scheduled::Level(2),
                launch(2),
                launch(3),
            ]
        );
    }

    /// Inactive launches do no device work and are left out; repetitions
    /// are one segment, each repetition's launches following the earlier
    /// ones they depend on.
    #[test]
    fn a_schedule_leaves_out_inactive_launches_and_carries_levels_across_repetitions() {
        let device = cpu_device();
        let kernel = copy_kernel(&device);
        let storage = (0..2)
            .map(|_| crate::memory::Charges::tally(&device).allocate(64, 64).unwrap())
            .collect::<Vec<_>>();
        let [a, b] = [&*storage[0], &*storage[1]];
        let calls = Calls {
            kernel: &kernel,
            calls: vec![
                Some([(a, 0..64), (b, 0..64)]),
                None,
                // Rewrites what the first reads: write after read.
                Some([(b, 0..64), (a, 0..64)]),
            ],
            timelines: HashMap::new(),
        };
        assert_eq!(
            schedule(&calls, 2),
            [
                Scheduled::Level(1),
                launch(0),
                Scheduled::Level(1),
                launch(2),
                Scheduled::Level(1),
                launch(0),
                Scheduled::Level(1),
                launch(2),
            ]
        );
    }

    /// The relative placement is alike exactly where the reaches meet alike:
    /// each allocation's reaches moved by one distance keep it, as does
    /// another allocation in an allocation's place; reaches moved apart, of
    /// another length, sharing an allocation they did not, or fewer change
    /// it.
    #[test]
    fn the_relative_placement_follows_how_reaches_meet() {
        let device = cpu_device();
        let kernel = copy_kernel(&device);
        let storage = (0..3)
            .map(|_| crate::memory::Charges::tally(&device).allocate(256, 64).unwrap())
            .collect::<Vec<_>>();
        let [a, b, other] = [&*storage[0], &*storage[1], &*storage[2]];
        let placed = |calls: Vec<Option<[(&Allocation, Range<u64>); 2]>>| {
            let count = calls.len();
            relative_placement(
                &Calls {
                    kernel: &kernel,
                    calls,
                    timelines: HashMap::new(),
                },
                0..count,
            )
        };
        let base = placed(vec![Some([(a, 0..64), (b, 0..64)]), Some([(a, 64..128), (b, 64..128)])]);
        for alike in [
            // Every reach of `a` moved by 64 bytes, of `b` by 128.
            placed(vec![Some([(a, 64..128), (b, 128..192)]), Some([(a, 128..192), (b, 192..256)])]),
            // Another allocation in `a`'s place.
            placed(vec![Some([(other, 0..64), (b, 0..64)]), Some([(other, 64..128), (b, 64..128)])]),
        ] {
            assert_eq!(base, alike);
        }
        for changed in [
            // `a`'s second reach moved apart from its first: now it meets it.
            placed(vec![Some([(a, 0..64), (b, 0..64)]), Some([(a, 32..96), (b, 64..128)])]),
            // Of another length.
            placed(vec![Some([(a, 0..64), (b, 0..64)]), Some([(a, 64..128), (b, 64..96)])]),
            // One allocation where there were two.
            placed(vec![Some([(a, 0..64), (a, 128..192)]), Some([(a, 64..128), (a, 192..256)])]),
            // A reach fewer.
            placed(vec![Some([(a, 0..64), (b, 0..64)]), None]),
        ] {
            assert_ne!(base, changed);
        }
    }

    #[test]
    fn a_segment_orders_its_launches_by_level() {
        let mut schedule = Vec::new();
        let mut segment = vec![(0, 0, 0), (1, 1, 0), (0, 2, 0), (2, 3, 0), (1, 4, 0)];
        order_segment(&mut segment, &mut schedule);
        let launch = |index| Scheduled::Launch { index, ordinal: 0 };
        assert_eq!(
            schedule,
            [
                Scheduled::Level(2),
                launch(0),
                launch(2),
                Scheduled::Level(2),
                launch(1),
                launch(4),
                Scheduled::Level(1),
                launch(3),
            ]
        );
        assert!(segment.is_empty());
    }

    #[test]
    fn extend_logical_splits_lent_prefix_and_pool_suffix() {
        let device = cpu_device();
        let table = crate::memory::Charges::tally(&device).allocate(256, 64).unwrap();
        let slab_bytes = 64u64;
        let lender_id = 777u64;
        let lender_base = 1024u64;
        let logical_id = 999u64;
        // 2 lent slots + 4 pool slots (3 backed, 1 free).
        let regions_4 = vec![
            Some((lender_id, lender_base, slab_bytes)),
            Some((lender_id, lender_base + slab_bytes, slab_bytes)),
            Some((10, 0, slab_bytes)),
            Some((10, 128, slab_bytes)),
            Some((11, 0, slab_bytes)),
            None,
        ];
        let reach_4 = SlabReach::for_test(
            slab_bytes,
            regions_4,
            logical_id,
            0,
            Some((lender_id, lender_base, 2 * slab_bytes)),
        );

        // Spanning lent + pool emits exactly 3 reaches: Table, physical lender, logical pool.
        let mut out = Vec::new();
        reach_4.extend_logical(0, &table, 0, 0, 6 * slab_bytes, &mut out);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].through, Through::Table);
        assert_eq!((out[1].allocation, out[1].offset, out[1].bytes, out[1].through), (lender_id, lender_base, 2 * slab_bytes, Through::Slab));
        assert_eq!((out[2].allocation, out[2].offset, out[2].bytes, out[2].through), (logical_id, 2 * slab_bytes, 4 * slab_bytes, Through::Slab));

        // Shrinking pool from 3 backed slots to 2 leaves extend_logical bit-for-bit identical.
        let regions_3 = vec![
            Some((lender_id, lender_base, slab_bytes)),
            Some((lender_id, lender_base + slab_bytes, slab_bytes)),
            Some((10, 0, slab_bytes)),
            Some((10, 128, slab_bytes)),
            None,
            None,
        ];
        let reach_3 = SlabReach::for_test(
            slab_bytes,
            regions_3,
            logical_id,
            0,
            Some((lender_id, lender_base, 2 * slab_bytes)),
        );
        let mut out_shrunk = Vec::new();
        reach_3.extend_logical(0, &table, 0, 0, 6 * slab_bytes, &mut out_shrunk);
        assert_eq!(out.len(), out_shrunk.len());
        for (a, b) in out.iter().zip(&out_shrunk) {
            assert_eq!((a.buffer, a.allocation, a.offset, a.bytes, a.through), (b.buffer, b.allocation, b.offset, b.bytes, b.through));
        }

        // Unbacked pool slice emits only Table (no logical pool reach).
        let mut out_empty_pool = Vec::new();
        reach_3.extend_logical(0, &table, 0, 4 * slab_bytes, 2 * slab_bytes, &mut out_empty_pool);
        assert_eq!(out_empty_pool.len(), 1);
        assert_eq!(out_empty_pool[0].through, Through::Table);

        // Slice wholly inside lent prefix emits only Table + physical lender.
        let mut out_lent_only = Vec::new();
        reach_3.extend_logical(0, &table, 0, 0, slab_bytes, &mut out_lent_only);
        assert_eq!(out_lent_only.len(), 2);
        assert_eq!((out_lent_only[1].allocation, out_lent_only[1].offset, out_lent_only[1].bytes), (lender_id, lender_base, slab_bytes));
    }

    fn dag_edges(launches: &[(Vec<Access>, bool)]) -> Vec<Vec<usize>> {
        let mut dag = DagOrder::default();
        let mut after = Vec::new();
        launches
            .iter()
            .enumerate()
            .map(|(node, (accesses, alone))| {
                dag.place_next(node, accesses, *alone, &mut after);
                after.clone()
            })
            .collect()
    }

    #[test]
    fn dag_independent_raw_war_waw_and_transitive_reduction() {
        // Independent writes to disjoint ranges or allocations have no predecessors.
        assert_eq!(
            dag_edges(&[
                (vec![write(1, 0..64)], false),
                (vec![write(1, 64..128)], false),
                (vec![write(2, 0..64)], false),
            ]),
            vec![Vec::<usize>::new(), vec![], vec![]]
        );

        // Multiple concurrent readers before a write: WAR depends on ALL readers.
        assert_eq!(
            dag_edges(&[
                (vec![write(1, 0..64)], false),             // 0: write buf 1
                (vec![read(1, 0..32), write(2, 0..32)], false), // 1: read [0..32)
                (vec![read(1, 32..64), write(3, 0..32)], false), // 2: read [32..64)
                (vec![read(1, 0..64), write(4, 0..64)], false), // 3: read [0..64)
                (vec![write(1, 0..64)], false),             // 4: WAR on 1, 2, 3 (0 is transitively covered)
            ]),
            vec![vec![], vec![0], vec![0], vec![0], vec![1, 2, 3]]
        );

        // WAW without intervening reads depends on prior writer.
        assert_eq!(
            dag_edges(&[
                (vec![write(1, 0..64)], false),
                (vec![write(1, 32..96)], false),
            ]),
            vec![vec![], vec![0]]
        );

        // Transitive reduction: 0 -> 1, and 2 reads both 0's and 1's outputs ->
        // 2 depends only on [1], preserving single-predecessor PDL!
        assert_eq!(
            dag_edges(&[
                (vec![write(1, 0..64)], false),                 // 0: rmsnorm
                (vec![read(1, 0..64), write(2, 0..32)], false), // 1: router
                (vec![read(1, 0..64), read(2, 0..32), write(3, 0..64)], false), // 2: expand
            ]),
            vec![vec![], vec![0], vec![1]]
        );

        // Alone (resident) launch waits for all current sinks, and later
        // independent launches follow it.
        assert_eq!(
            dag_edges(&[
                (vec![write(1, 0..64)], false), // 0
                (vec![write(2, 0..64)], false), // 1
                (vec![write(3, 0..64)], true),  // 2 (alone): waits for 0 and 1
                (vec![write(4, 0..64)], false), // 3: follows alone node 2
                (vec![write(5, 0..64)], false), // 4: follows alone node 2
            ]),
            vec![vec![], vec![], vec![0, 1], vec![2], vec![2]]
        );
    }

    #[test]
    fn dag_reset_isolates_segments() {
        let mut dag = DagOrder::default();
        let mut after = Vec::new();
        dag.place_next(0, &[write(1, 0..64)], false, &mut after);
        assert!(after.is_empty());
        dag.reset(1);
        dag.place_next(1, &[read(1, 0..64)], false, &mut after);
        assert!(after.is_empty());
        dag.place_next(2, &[write(1, 0..64)], false, &mut after);
        assert_eq!(after, vec![1]);
    }

    #[test]
    fn dag_matches_naive_hazard_reachability() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..20 {
            let n = 40usize;
            let mut launches = Vec::with_capacity(n);
            for _ in 0..n {
                let alone = next() % 13 == 0;
                let count = (next() % 4) as usize + 1;
                let mut accesses = Vec::with_capacity(count);
                for _ in 0..count {
                    let alloc = next() % 4;
                    let start = (next() % 8) * 16;
                    let len = ((next() % 4) + 1) * 16;
                    let is_write = next() % 3 == 0;
                    accesses.push(access(alloc, start..start + len, is_write));
                }
                launches.push((accesses, alone));
            }
            let edges = dag_edges(&launches);
            // Compute transitive reachability from DagOrder edges.
            let mut reach = vec![vec![false; n]; n];
            for i in 0..n {
                for &p in &edges[i] {
                    assert!(p < i);
                    reach[i][p] = true;
                    for k in 0..p {
                        if reach[p][k] {
                            reach[i][k] = true;
                        }
                    }
                }
            }
            // Compute naive transitive reachability from direct conflicts + alone.
            let mut naive = vec![vec![false; n]; n];
            for i in 0..n {
                let (ref acc_i, alone_i) = launches[i];
                for j in 0..i {
                    let (ref acc_j, alone_j) = launches[j];
                    let conflict = alone_i
                        || alone_j
                        || acc_i.iter().any(|a| {
                            acc_j.iter().any(|b| {
                                a.allocation == b.allocation
                                    && (a.write || b.write)
                                    && crate::api::tensor::meet(&a.bytes, &b.bytes)
                            })
                        });
                    if conflict {
                        naive[i][j] = true;
                        for k in 0..j {
                            if naive[j][k] {
                                naive[i][k] = true;
                            }
                        }
                    }
                }
            }
            assert_eq!(reach, naive, "DagOrder reachability diverged from naive hazard reachability");
        }
    }

    #[test]
    fn schedule_calls_groups_independent_levels_and_breaks_at_marks() {
        let device = cpu_device();
        let kernel = copy_kernel(&device);
        let storage = (0..5)
            .map(|_| crate::memory::Charges::tally(&device).allocate(64, 64).unwrap())
            .collect::<Vec<_>>();
        let [a, b, c, d, e] = [
            &*storage[0],
            &*storage[1],
            &*storage[2],
            &*storage[3],
            &*storage[4],
        ];
        // 0: a -> b (level 0)
        // 1: b -> c (level 1, depends on 0)
        // 2: a -> d (level 0, independent of 0 and 1 -> reordered ahead of 1)
        // --- mark at call 3 ---
        // 3: c -> e[0..32] (level 0 of post-mark segment, barrier after mark)
        // 4: d -> e[32..64] (level 0 of post-mark segment, concurrent with 3)
        let calls = Calls {
            kernel: &kernel,
            calls: vec![
                Some([(a, 0..64), (b, 0..64)]),
                Some([(b, 0..64), (c, 0..64)]),
                Some([(a, 0..64), (d, 0..64)]),
                Some([(c, 0..64), (e, 0..32)]),
                Some([(d, 0..64), (e, 32..64)]),
            ],
            timelines: HashMap::new(),
        };
        let encoded = calls.encoded();
        let (scheduled, marks) = schedule_calls(&calls, 0..5, &encoded, &[3]);
        assert_eq!(marks, vec![3]);
        assert_eq!(
            scheduled,
            vec![
                LevelLaunch { offset: 0, ordinal: 0, barrier: false },
                LevelLaunch { offset: 2, ordinal: 0, barrier: false },
                LevelLaunch { offset: 1, ordinal: 0, barrier: true },
                LevelLaunch { offset: 3, ordinal: 0, barrier: true },
                LevelLaunch { offset: 4, ordinal: 0, barrier: false },
            ]
        );
        // Non-zero segment base returns offsets relative to `calls.start`.
        let (sub_scheduled, sub_marks) = schedule_calls(&calls, 3..5, &encoded, &[]);
        assert!(sub_marks.is_empty());
        assert_eq!(
            sub_scheduled,
            vec![
                LevelLaunch { offset: 0, ordinal: 0, barrier: false },
                LevelLaunch { offset: 1, ordinal: 0, barrier: false },
            ]
        );
    }

    #[test]
    fn dag_order_place_next_scoped_isolates_lane_barriers_while_tracking_shared_hazards() {
        let mut dag = DagOrder::default();
        let mut after = Vec::new();
        let shared = 100u64;

        // Lane A (scope_base = 0): node 0 writes shared[0..64], node 1 is `alone = true`.
        let mut floor_a = None;
        let mut sinks_a = Vec::new();
        dag.place_next_scoped(
            0,
            &[write(shared, 0..64)],
            false,
            0,
            &mut floor_a,
            &mut sinks_a,
            &mut after,
        );
        assert!(after.is_empty());
        dag.place_next_scoped(1, &[], true, 0, &mut floor_a, &mut sinks_a, &mut after);
        assert_eq!(after, vec![0]);
        assert_eq!(floor_a, Some(1));

        // Lane B (scope_base = 2): disjoint allocation `shared + 1` MUST NOT
        // be forced behind Lane A's `alone` barrier node 1!
        let mut floor_b = None;
        let mut sinks_b = Vec::new();
        dag.place_next_scoped(
            2,
            &[write(shared + 1, 0..64)],
            false,
            2,
            &mut floor_b,
            &mut sinks_b,
            &mut after,
        );
        assert!(
            after.is_empty(),
            "independent Lane B must not depend on Lane A's scoped barrier: got {after:?}"
        );

        // Node 3 in Lane B reads `shared[0..64]` (written by node 0 BEFORE node 1):
        // global `reached` hazard MUST still force edge `0 -> 3`.
        dag.place_next_scoped(
            3,
            &[read(shared, 0..64)],
            false,
            2,
            &mut floor_b,
            &mut sinks_b,
            &mut after,
        );
        assert_eq!(after, vec![0]);

        // Node 4 in Lane A has no data hazards, so it follows Lane A's `floor_a` (1),
        // NEVER Lane B's nodes 2 or 3.
        dag.place_next_scoped(4, &[], false, 0, &mut floor_a, &mut sinks_a, &mut after);
        assert_eq!(after, vec![1]);
    }

    #[test]
    fn dag_order_pdl_admits_pure_raw_and_rejects_war_and_waw() {
        let mut dag = DagOrder::default();
        let mut after = Vec::new();
        let mut floor = None;
        let mut sinks = Vec::new();

        // Node 0: reads X (alloc 1), writes Y (alloc 2).
        let pdl0 = dag.place_next_scoped(
            0,
            &[read(1, 0..64), write(2, 0..64)],
            false,
            0,
            &mut floor,
            &mut sinks,
            &mut after,
        );
        assert!(!pdl0);

        // Node 1: pure WAR on X (writes alloc 1) -> MUST reject PDL!
        let pdl1 = dag.place_next_scoped(
            1,
            &[write(1, 0..64)],
            false,
            0,
            &mut floor,
            &mut sinks,
            &mut after,
        );
        assert_eq!(after, vec![0]);
        assert!(!pdl1, "WAR edge (pred reads X, succ writes X) must reject PDL");

        // Node 2: pure RAW from Node 0 on Y (reads alloc 2, writes disjoint alloc 3) -> admits PDL!
        let pdl2 = dag.place_next_scoped(
            2,
            &[read(2, 0..64), write(3, 0..64)],
            false,
            0,
            &mut floor,
            &mut sinks,
            &mut after,
        );
        assert_eq!(after, vec![0]);
        assert!(pdl2, "pure RAW edge with no WAR/WAW must admit PDL");

        // Node 3: WAW on alloc 3 (writes alloc 3) -> MUST reject PDL!
        let pdl3 = dag.place_next_scoped(
            3,
            &[write(3, 0..64)],
            false,
            0,
            &mut floor,
            &mut sinks,
            &mut after,
        );
        assert_eq!(after, vec![2]);
        assert!(!pdl3, "WAW edge must reject PDL");

        // Node 4: writes alloc 4, reads alloc 5 -> Node 5 reads alloc 4 AND writes alloc 5 (RAW + WAR) -> MUST reject PDL!
        let _ = dag.place_next_scoped(
            4,
            &[write(4, 0..64), read(5, 0..64)],
            false,
            0,
            &mut floor,
            &mut sinks,
            &mut after,
        );
        let pdl5 = dag.place_next_scoped(
            5,
            &[read(4, 0..64), write(5, 0..64)],
            false,
            0,
            &mut floor,
            &mut sinks,
            &mut after,
        );
        assert_eq!(after, vec![4]);
        assert!(!pdl5, "mixed RAW + WAR edge must reject PDL");
    }
}
