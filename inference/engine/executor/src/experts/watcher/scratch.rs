//! Scratch requests (`routed_scratch_request`): a prompt group's experts
//! served through records it holds. Each request is taken as its step's
//! front publishes it, in step order: of the experts no earlier step of the
//! group routed at its layer, the hits, those the layer's map holds for the
//! step as the device's pass resolves them (`StampedMap::resolve`), are
//! read where the bank holds them, and the rest (the cold experts) read
//! through the conveyor into the conveyor's records, each once per group,
//! at once or as soon as a record frees (`Scratch::convey`), and converted
//! by the rounds into the scratch, slot `e` of the layer's view holding
//! expert `e`, which the pass reads it from (`routed_experts`' `expert_*`).
//! Each request is served once its first round arrives: once the group holds
//! every record the scratch lies in, then converted round by round, each
//! expert of a round appended to the round's landing list as it is held
//! whole in the conveyor, which the round's launch (`routed_round`)
//! converts while the rest are read. A group runs as a wavefront: a step's front at a layer follows
//! its back at the layer before, so a layer's requests are taken while the
//! layer before is served, and every one before the layer's first round.
//!
//! No expert memory is a prompt group's alone: the conveyor and the
//! scratch lie in the bottom records of their lender (`planning::ScratchPlan`,
//! `planning::ConveyorCarrier`): on unified memory both in the one store's,
//! beside a discrete device the conveyor in the host tier's and the scratch
//! in the lender's bank records, the pass's. They are the group's lease,
//! granted from its first request on (`Directory::lease`) and returned
//! empty, so it takes no other layer's records: every
//! layer keeps its decode experts through it. Its last step seeds where the
//! device reads, the bank beside a host tier and the one store on unified
//! memory alike, copying its experts' slots into records the ranking gives
//! them (`Directory::seed`), in place of less ranked experts, mapped past
//! the group.
//! A claim takes no record a step that may still resolve it names: the
//! group runs after every step begun before it, a claimed record's expert
//! is unmapped from the group's first step on, and the group's steps read
//! the map only at a pass (`routed_pass_map`), so what they may read is
//! what the host counted as hits. The lent records are claimed before any
//! hit is taken, so none lies in one; a seed that takes a hit of the next
//! layer, whose rounds have not arrived, makes it a read
//! ([`Scratch::demote`]). An expert placed meanwhile (a promotion's, an earlier group's seed) is
//! mapped from the first step not yet begun, after every step of the
//! group, which all begin together: the group's steps resolve it absent,
//! so their requests read it.
//!
//! A cold expert the host tier keeps whole is not read and takes no
//! conveyor record: its request's round 0 answer lists it, (tier record,
//! scratch slot), and the fill's tier copy after round 0 reads the tier
//! record, in the resident form, in place into its scratch slot. The tier
//! record is held from that answer until the device is past the group. The
//! answer is host work into host memory, as every answer of a device wait
//! is: the device does the moving, in work already in the graph behind the
//! wait. The rounds convert only the experts read from the file, and their
//! lists name only those.

use super::core::{At, Core, Listed, Taken};
use super::link::Copier;
use super::prefetch::Prefetch;
use super::telemetry::{Anticipation, GroupLayer, Mark, RequestCost};
use super::{Shared, Step, low_word};
use crate::experts::{ListBounds, Words};
use crate::experts::compute::Urgency;
use crate::experts::conveyor::{Conveyor, ConveyorLanding, Serving, State, readiness};
use crate::experts::copies::{BatchItem, Run, Signal};
use crate::experts::directory::{BankRecord, Directory, HostRecord, Point, SeedMode};
use crate::experts::host_records::{Claim, Taking};
use crate::experts::landing::Converting;
use crate::experts::source::Read;
use crate::experts::staging::Staged;
use crate::experts::transport::{DestSlot, PassKey, PassReaderEvent, ReaderId, ScratchGenId};
use seismic_io::Want;
use magnitude_kernels::constants;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

/// Derived probability that a uniformly routed expert of a layer with
/// `experts` experts and top-`selected` routing is chosen at least once
/// across `tokens` prompt tokens: `1 - ((E - K) / E)^M`.
fn prefill_hit_probability(experts: usize, selected: usize, tokens: f64) -> f64 {
    if experts == 0 || selected == 0 || tokens <= 0.0 {
        return 0.0;
    }
    if selected >= experts {
        return 1.0;
    }
    let miss = (experts - selected) as f64 / experts as f64;
    1.0 - miss.powf(tokens)
}

/// Explicit causal observation state for the active prompt group's cold-tail
/// routing rate (`routed / total` over the exact initially-cold expert set of
/// completed layers). Starts `Unknown` on layer 0 so speculative sweeps never
/// guess before observing actual routing skew.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TailObservation {
    Unknown,
    Observed { routed: u64, total: u64 },
}

/// Causal cold-tail hit probability `p_tail` derived from `obs` and capped by
/// `uniform_p`: returns `None` while `TailObservation::Unknown` (or when zero
/// initially-cold experts were observed), delegating admission solely to
/// `ReadAdmission::break_even` with zero arbitrary thresholds.
fn observed_cold_tail_hit_rate(obs: TailObservation, uniform_p: f64) -> Option<f64> {
    match obs {
        TailObservation::Unknown => None,
        TailObservation::Observed { routed, total } if total > 0 => {
            Some((routed as f64 / total as f64).clamp(0.0, 1.0).min(uniform_p))
        }
        TailObservation::Observed { .. } => None,
    }
}

/// Exact empirical cold-tail observation `(routed_cold, total_cold)` computed
/// strictly over a tier's initial uncached bitmap (`initial_cold`) and its
/// prompt routing summary (`group_routes`), completely invariant to speculative
/// issue, adoption, or eviction.
fn count_initial_cold_routed(initial_cold: &[bool], group_routes: &[Option<GroupRoute>]) -> (u64, u64) {
    let mut routed = 0u64;
    let mut total = 0u64;
    for (&was_cold, route) in initial_cold.iter().zip(group_routes.iter()) {
        if was_cold {
            total += 1;
            if route.is_some() {
                routed += 1;
            }
        }
    }
    (routed, total)
}

/// Maximum queued background (`ahead`) host conversions bounded by the
/// larger of the storage volume's measured knee depth in experts
/// (`ceil(knee / expert_bytes)`) and the host conversion pool's `workers`
/// count, keeping both the drive and CPU conversion workers saturated without
/// backlogging decode demand.
fn ahead_queue_bound(knee_bytes: u64, expert_bytes: u64, workers: usize) -> usize {
    let drive_bound = knee_bytes.div_ceil(expert_bytes.max(1)) as usize;
    drive_bound.max(workers).max(1)
}

/// Whether a speculative cross-layer prefill prefetch with derived hit
/// probability `hit_prob` is admitted by `admission`'s cost-model break-even
/// (`ReadAdmission::break_even(expert_bytes, idle_s)`).
fn admits_prefill_prefetch(
    hit_prob: f64,
    admission: &magnitude_cost_model::ReadAdmission,
    expert_bytes: u64,
    idle_s: f64,
) -> bool {
    hit_prob > 0.0
        && admission.admits(
            hit_prob,
            magnitude_cost_model::Bytes(expert_bytes),
            magnitude_cost_model::Seconds::non_negative(idle_s),
        )
}

/// Build a drive-grounded [`magnitude_cost_model::ReadAdmission`] for
/// cross-layer prefill prefetch from the calibrated `LINK_STORAGE_NVME` quote.
fn prefill_storage_admission(expert_bytes: u64) -> magnitude_cost_model::ReadAdmission {
    let line = seismic_io::global_plane()
        .quote(seismic_io::LINK_STORAGE_NVME, expert_bytes)
        .and_then(|q| {
            let spb = if q.effective_bps.is_finite() && q.effective_bps > 0.0 {
                1.0 / q.effective_bps
            } else {
                0.0
            };
            magnitude_cost_model::ReadLine::new(q.latency_s.max(0.0), spb).ok()
        });
    magnitude_cost_model::ReadAdmission::drive(
        magnitude_cost_model::Terms {
            drive: 1.0,
            ..magnitude_cost_model::Terms::default()
        },
        line,
        None,
        None,
    )
}

/// Compact FIFO ring allocator over the lender's existing `0..capacity` (`lent`)
/// VRAM scratch slots for cross-layer pipelined prefill on `Placer::Tier`
/// (`0 B` extra VRAM), governed by **generation-scoped reservations**.
///
/// Each `(group, layer, set_start, window)` allocates a unique monotonic
/// [`ScratchGenId`] that owns:
/// - its dynamic `ScratchRing` slot leases (including zero-slot leases when
///   `count == 0` so `WindowTable` stays live),
/// - its producer state (`producer_open` + in-flight `Copies` batch tickets and
///   their pinned `HostRecord` source pins, covering both H2D fill copies and
///   D2D seed copies that read scratch),
/// - its GPU reader state (`readers_open` + `active_readers: HashSet<ReaderId>`).
///
/// A generation retires **exactly once** and **only when**:
/// 1. It is not quarantined,
/// 2. The producer has stopped writing (`!producer_open`) AND every posted
///    `Copies` batch has definitely completed (`in_flight_copies.is_empty()`),
/// 3. Reader admission is closed (`!readers_open`) AND every registered GPU
///    reader has retired (`active_readers.is_empty()`).
///
/// Late/duplicate completions or `PassKey` reuse across groups/sets are
/// guaranteed no-ops because retirement addresses unique `ScratchGenId` +
/// `ReaderId` tokens. Queue faults, partial batch failures, or accepted GPU
/// submission registration/wait failures **quarantine** the generation so
/// uncertain GPU storage and source pins are never prematurely freed.
#[derive(Default)]
struct ScratchRing {
    head: usize,
    tail: usize,
    used: usize,
    capacity: usize,
    form: Vec<usize>,
    next_generation: u64,
    generations: BTreeMap<ScratchGenId, GenerationState>,
    active_producer: HashMap<(Step, usize, usize, u64), ScratchGenId>,
    in_flight: VecDeque<RingLease>,
}

struct GenerationState {
    pass: PassKey,
    producer_open: bool,
    published_any: bool,
    any_copy_posted: bool,
    in_flight_gpu_converts: usize,
    in_flight_copies: Vec<(u64, Vec<(usize, HostRecord)>)>,
    readers_open: bool,
    active_readers: HashSet<ReaderId>,
    quarantined: bool,
    retired: bool,
}

struct RingLease {
    generation: ScratchGenId,
    pass: PassKey,
    count: usize,
    released: bool,
}

impl ScratchRing {
    /// Return the active generation for `(group, layer, set_start, window)`,
    /// or create a new monotonic generation-scoped reservation.
    fn begin_or_get_generation(&mut self, group: Step, layer: usize, set_start: usize, window: u64) -> PassKey {
        if let Some(&id) = self.active_producer.get(&(group, layer, set_start, window)) {
            if let Some(gen) = self.generations.get(&id) {
                return gen.pass;
            }
        }
        self.next_generation += 1;
        let generation = ScratchGenId(self.next_generation);
        let pass = PassKey { generation, group, layer, set_start, window };
        self.generations.insert(
            generation,
            GenerationState {
                pass,
                producer_open: true,
                published_any: false,
                any_copy_posted: false,
                in_flight_gpu_converts: 0,
                in_flight_copies: Vec::new(),
                readers_open: true,
                active_readers: HashSet::new(),
                quarantined: false,
                retired: false,
            },
        );
        self.active_producer.insert((group, layer, set_start, window), generation);
        pass
    }

    /// Whether `count` slots can be allocated for `form` of `capacity` without
    /// aliasing any currently in-flight generation.
    fn can_alloc(&self, form: &[usize], capacity: usize, count: usize) -> bool {
        if count == 0 {
            return true;
        }
        if count > capacity {
            return false;
        }
        if self.used == 0 {
            return true;
        }
        self.form.as_slice() == form && self.capacity == capacity && self.used + count <= self.capacity
    }

    /// Allocate `count` dynamic scratch slots in `0..capacity` for `pass`.
    /// Even when `count == 0`, records a zero-slot lease so
    /// [`Self::has_live_set`] and [`Self::has_live_layer`] stay `true` until
    /// `pass.generation` retires on the GPU (preventing a later pass set's
    /// `clear_windows()` or `advance()`'s `reset_windows()` from racing with
    /// an earlier pass reading `-2` hits from `WindowTable`).
    /// Panics if [`Self::can_alloc`] does not hold or `pass.generation` is not
    /// an active generation.
    fn alloc(&mut self, pass: PassKey, form: &[usize], capacity: usize, count: usize) -> Vec<usize> {
        assert!(
            self.generations.contains_key(&pass.generation),
            "ScratchRing::alloc called for unknown or retired generation {:?}",
            pass.generation,
        );
        if count == 0 {
            self.in_flight.push_back(RingLease {
                generation: pass.generation,
                pass,
                count: 0,
                released: false,
            });
            return Vec::new();
        }
        assert!(
            self.can_alloc(form, capacity, count),
            "ScratchRing::alloc({count}) exceeds capacity {capacity} (used {}, current cap {})",
            self.used,
            self.capacity
        );
        if self.used == 0 {
            self.head = 0;
            self.tail = 0;
            self.capacity = capacity;
            self.form.clear();
            self.form.extend_from_slice(form);
        }
        let start = self.tail;
        let mut slots = Vec::with_capacity(count);
        for offset in 0..count {
            slots.push((start + offset) % self.capacity);
        }
        self.tail = (self.tail + count) % self.capacity;
        self.used += count;
        self.in_flight.push_back(RingLease {
            generation: pass.generation,
            pass,
            count,
            released: false,
        });
        slots
    }

    /// Attach an in-flight `Copies` batch ticket (and its pinned source
    /// `HostRecord`s, which may be empty for seed-only D2D batches reading
    /// scratch) to `generation`.
    fn record_copy_batch(&mut self, generation: ScratchGenId, ticket: u64, held: Vec<(usize, HostRecord)>) {
        if let Some(gen) = self.generations.get_mut(&generation) {
            gen.any_copy_posted = true;
            gen.in_flight_copies.push((ticket, held));
        }
    }

    fn mark_published(&mut self, generation: ScratchGenId) {
        if let Some(gen) = self.generations.get_mut(&generation) {
            gen.published_any = true;
        }
    }

    fn has_published(&self, generation: ScratchGenId) -> bool {
        self.generations.get(&generation).is_some_and(|gen| gen.published_any)
    }

    fn has_posted_copies(&self, generation: ScratchGenId) -> bool {
        self.generations
            .get(&generation)
            .is_some_and(|gen| gen.any_copy_posted || gen.in_flight_gpu_converts > 0)
    }

    fn record_gpu_convert(&mut self, generation: ScratchGenId) {
        let gen = self
            .generations
            .get_mut(&generation)
            .unwrap_or_else(|| panic!("invariant violated: record_gpu_convert for unknown generation {generation:?}"));
        assert!(
            !gen.quarantined && !gen.retired,
            "invariant violated: record_gpu_convert for non-live generation {generation:?}"
        );
        gen.any_copy_posted = true;
        gen.in_flight_gpu_converts += 1;
    }

    fn finish_gpu_convert(&mut self, generation: ScratchGenId) -> bool {
        let Some(gen) = self.generations.get_mut(&generation) else {
            // Stale completion for an already-retired generation; cannot affect
            // any current generation's lease.
            return false;
        };
        assert!(
            gen.in_flight_gpu_converts > 0,
            "invariant violated: duplicate or unmatched finish_gpu_convert for generation {generation:?}"
        );
        gen.in_flight_gpu_converts -= 1;
        self.try_retire(generation)
    }

    fn is_live(&self, generation: ScratchGenId) -> bool {
        self.generations
            .get(&generation)
            .is_some_and(|gen| !gen.quarantined && !gen.retired)
    }

    /// Whether a completing GPU conversion for `generation` may credit device
    /// landings and enqueue D2H warming: excludes quarantined, retired, AND
    /// closed-but-still-pinned generations (`!producer_open && !readers_open`)
    /// draining during `clear_past` / cancellation.
    fn accepts_settlement_credit(&self, generation: ScratchGenId) -> bool {
        self.generations
            .get(&generation)
            .is_some_and(|gen| !gen.quarantined && !gen.retired && (gen.producer_open || gen.readers_open))
    }

    /// True ONLY when `generation` is live (non-quarantined, non-retired) and
    /// none of `tickets` remain in flight in `in_flight_copies`.
    ///
    /// Used when a step finishes with `items.is_empty()`: steps that never
    /// posted an unpublished (`publish_sync == false`) partial batch pass `&[]`
    /// and publish immediately without stalling on an earlier step's already-
    /// published `TransferSync` (which `enqueue_prefill_dma` waits on via GPU
    /// semaphore), while steps with earlier unpublished partial batches still
    /// wait for those exact tickets to settle.
    fn copies_settled(&self, generation: ScratchGenId, tickets: &[u64]) -> bool {
        self.generations.get(&generation).is_some_and(|gen| {
            !gen.quarantined
                && !gen.retired
                && tickets
                    .iter()
                    .all(|ticket| !gen.in_flight_copies.iter().any(|(in_flight, _)| in_flight == ticket))
        })
    }

    /// Mark that the producer has finished posting all places/batches for
    /// `generation`, and retire `generation` if all retirement conditions hold.
    fn finish_producer(&mut self, generation: ScratchGenId) -> bool {
        let Some(gen) = self.generations.get_mut(&generation) else {
            return false;
        };
        let key = (gen.pass.group, gen.pass.layer, gen.pass.set_start, gen.pass.window);
        if self.active_producer.get(&key) == Some(&generation) {
            self.active_producer.remove(&key);
        }
        gen.producer_open = false;
        self.try_retire(generation)
    }

    /// Finish the active producer for `(group, layer, set_start, window)` if
    /// one is still open.
    fn finish_active_producer(&mut self, group: Step, layer: usize, set_start: usize, window: u64) -> bool {
        if let Some(&id) = self.active_producer.get(&(group, layer, set_start, window)) {
            self.finish_producer(id)
        } else {
            false
        }
    }

    /// Register a GPU reader on `generation`. Returns `false` if reader
    /// admission is already closed or `generation` is unknown/retired/quarantined.
    fn register_reader(&mut self, generation: ScratchGenId, reader: ReaderId) -> bool {
        let Some(gen) = self.generations.get_mut(&generation) else {
            return false;
        };
        if !gen.readers_open || gen.quarantined || gen.retired {
            return false;
        }
        gen.active_readers.insert(reader)
    }

    /// Close reader admission for `generation` BEFORE checking whether any
    /// active readers remain, then retire `generation` if all conditions hold.
    fn close_readers(&mut self, generation: ScratchGenId) -> bool {
        let Some(gen) = self.generations.get_mut(&generation) else {
            return false;
        };
        gen.readers_open = false;
        self.try_retire(generation)
    }

    /// Retire one registered GPU reader on `generation`. Late or duplicate
    /// callbacks (unknown generation or unknown reader) are guaranteed no-ops.
    fn retire_reader(&mut self, generation: ScratchGenId, reader: ReaderId) -> bool {
        let Some(gen) = self.generations.get_mut(&generation) else {
            return false;
        };
        if !gen.active_readers.remove(&reader) {
            return false;
        }
        self.try_retire(generation)
    }

    /// Quarantine `generation` so its `ScratchRing` slots, `WindowTable`, and
    /// pinned `HostRecord` source pins are NEVER freed after uncertain device
    /// state (queue fault, partial batch failure, or post-submit failure).
    fn quarantine(&mut self, generation: ScratchGenId) {
        if let Some(gen) = self.generations.get_mut(&generation) {
            let key = (gen.pass.group, gen.pass.layer, gen.pass.set_start, gen.pass.window);
            if self.active_producer.get(&key) == Some(&generation) {
                self.active_producer.remove(&key);
            }
            gen.quarantined = true;
            gen.producer_open = false;
            gen.readers_open = false;
        }
    }

    /// Apply one FIFO [`PassReaderEvent`] from `ExpertTransport`. Returns
    /// `true` if applying the event retired a generation.
    fn apply_reader_event(&mut self, event: PassReaderEvent) -> bool {
        match event {
            PassReaderEvent::Registered { key, reader } => {
                self.register_reader(key.generation, reader);
                false
            }
            PassReaderEvent::Retired { key, reader } => self.retire_reader(key.generation, reader),
            PassReaderEvent::Closed { key } => self.close_readers(key.generation),
            PassReaderEvent::Quarantined { key } => {
                self.quarantine(key.generation);
                false
            }
        }
    }

    /// Poll all in-flight `Copies` batches across active non-quarantined
    /// generations. Returns `(released_host_records, first_error, progressed)`:
    /// - `Ok(true)`: returns that batch's `HostRecord`s to be unheld and tries
    ///   to retire the generation.
    /// - `Ok(false)`: keeps the batch in flight.
    /// - `Err(error)`: quarantines the generation (keeping its `HostRecord`s
    ///   pinned and its `ScratchRing` slots withheld!) and reports `error`.
    fn settle_copies(
        &mut self,
        completed: impl Fn(u64) -> Result<bool, String>,
    ) -> (Vec<(usize, HostRecord)>, Option<String>, bool) {
        let gen_ids: Vec<ScratchGenId> = self
            .generations
            .iter()
            .filter_map(|(&id, gen)| (!gen.quarantined && !gen.in_flight_copies.is_empty()).then_some(id))
            .collect();
        let mut released_records = Vec::new();
        let mut first_error = None;
        let mut progressed = false;
        for id in gen_ids {
            let mut faulted = false;
            if let Some(gen) = self.generations.get_mut(&id) {
                let mut remaining = Vec::new();
                for (ticket, records) in std::mem::take(&mut gen.in_flight_copies) {
                    match completed(ticket) {
                        Ok(false) => remaining.push((ticket, records)),
                        Ok(true) => {
                            released_records.extend(records);
                            progressed = true;
                        }
                        Err(error) => {
                            // Keep source pins held on uncertain device fault!
                            remaining.push((ticket, records));
                            if first_error.is_none() {
                                first_error = Some(error);
                            }
                            faulted = true;
                            progressed = true;
                        }
                    }
                }
                gen.in_flight_copies = remaining;
            }
            if faulted {
                self.quarantine(id);
            } else if self.try_retire(id) {
                progressed = true;
            }
        }
        (released_records, first_error, progressed)
    }

    /// Close producer and reader admission for any remaining non-quarantined
    /// generations belonging to `group` once the entire group has ended on the
    /// device (`clear_past`). Still waits for any already-registered GPU
    /// readers or in-flight `Copies` batches before retiring.
    fn close_group_admission(&mut self, group: Step) -> bool {
        let gen_ids: Vec<ScratchGenId> = self
            .generations
            .iter()
            .filter_map(|(&id, gen)| (!gen.quarantined && gen.pass.group == group).then_some(id))
            .collect();
        let mut retired = false;
        for id in gen_ids {
            retired |= self.finish_producer(id);
            retired |= self.close_readers(id);
        }
        retired
    }

    /// Retire `generation` if and only if all retirement conditions hold.
    /// Enforces **exactly one release**.
    fn try_retire(&mut self, generation: ScratchGenId) -> bool {
        let ready = self.generations.get(&generation).is_some_and(|gen| {
            !gen.retired
                && !gen.quarantined
                && !gen.producer_open
                && gen.in_flight_gpu_converts == 0
                && gen.in_flight_copies.is_empty()
                && !gen.readers_open
                && gen.active_readers.is_empty()
        });
        if !ready {
            return false;
        }
        if let Some(gen) = self.generations.get_mut(&generation) {
            gen.retired = true;
        }
        self.generations.remove(&generation);
        for lease in &mut self.in_flight {
            if lease.generation == generation && !lease.released {
                lease.released = true;
            }
        }
        self.drain_released();
        true
    }

    fn drain_released(&mut self) -> bool {
        let before_used = self.used;
        let before_len = self.in_flight.len();
        while self.in_flight.front().is_some_and(|lease| lease.released) {
            let lease = self.in_flight.pop_front().expect("front is Some");
            if lease.count > 0 {
                self.head = (self.head + lease.count) % self.capacity;
                self.used -= lease.count;
            }
        }
        if self.used == 0 {
            self.head = 0;
            self.tail = 0;
        }
        self.used < before_used || self.in_flight.len() < before_len
    }

    /// Whether any unretired (including quarantined) generation exists for
    /// `(layer, set_start)`.
    fn has_live_set(&self, layer: usize, set_start: usize) -> bool {
        self.generations
            .values()
            .any(|gen| !gen.retired && gen.pass.layer == layer && gen.pass.set_start == set_start)
    }

    /// Whether any unretired (including quarantined) generation exists for
    /// `layer`.
    fn has_live_layer(&self, layer: usize) -> bool {
        self.generations
            .values()
            .any(|gen| !gen.retired && gen.pass.layer == layer)
    }

    /// Whether any unretired generation (including quarantined ones) still
    /// exists. A quarantined generation never retires, so [`Scratch::clear_past`]
    /// cannot clear past it, return lent storage, or admit a subsequent prompt
    /// group whose `publish` asserts `!has_live_layer`.
    fn has_unretired(&self) -> bool {
        self.generations.values().any(|gen| !gen.retired)
    }

    /// Whether any generation has been quarantined due to uncertain device
    /// state.
    fn has_quarantined(&self) -> bool {
        self.generations.values().any(|gen| gen.quarantined)
    }
}

/// A step's request at the tier's layer, taken as it was published: the
/// experts it routed, and of those no earlier step of the group routed
/// there, the hits its map holds for the step (each with that record,
/// which its pass reads) and the rest, which its rounds convert.
#[derive(Clone)]
pub(super) struct Request {
    pub(super) sequence: Step,
    routed: Vec<usize>,
    hits: Vec<(usize, usize)>,
    cold: Vec<usize>,
}

/// Prompt-end recency half-life in tokens (`pe128`, Strata `moe_wave_plan`):
/// earlier prompt chunks decay by `2^{-chunk_tokens / 128}` as later chunks
/// arrive so VRAM seeding, HostTier retention, and final-wave round placement
/// prioritize the prompt-end experts needed for decode token 1.
const PE128_HALF_LIFE_TOKENS: f64 = 128.0;

fn pe128_decay(chunk_tokens: f64) -> f64 {
    if chunk_tokens <= 0.0 || !chunk_tokens.is_finite() {
        1.0
    } else {
        2.0_f64.powf(-chunk_tokens / PE128_HALF_LIFE_TOKENS)
    }
}

/// Group-wide routing summary for one expert at a tier's layer.
#[derive(Clone, Copy)]
struct GroupRoute {
    count: u32,
    /// Prompt-end recency weight (`pe128`, half-life 128 tokens) accumulated
    /// across the prompt group's chunks.
    pe_weight: f64,
    /// The last step of the group that routed this expert here.
    last: Step,
}

/// A cold expert's progression through scratch claiming and round scheduling.
#[derive(Clone, Copy)]
enum ColdStage {
    /// Assigned to its reader, scratch slot not yet claimed.
    Assigned,
    /// Scratch slot claimed (`claim_scratch`); either awaiting `fix_rounds`
    /// or copied from the host tier into its scratch slot.
    Claimed,
    /// Scratch slot claimed and scheduled in `round` of its reader's request.
    Scheduled(u32),
}

/// A cold expert's conveyor read status.
enum ColdRead {
    /// Waiting for a conveyor record (or for a host-tier landing).
    Deferred,
    /// Carried by the conveyor (reading/held/listed) or copied from the host tier.
    Active,
    /// Its file read failed; its reader fails at its round with `reason`.
    Failed(String),
}

/// Per-expert cold-read state within the open pass set.
struct ColdSlot {
    /// The step whose request reads this expert.
    reader: Step,
    stage: ColdStage,
    read: ColdRead,
    /// Dynamic `ScratchRing` slot assigned to this expert on `tier_copy_dma`
    /// (`None` on `Placer::Bank` / direct-mapped scratch).
    ring_slot: Option<usize>,
    /// Compact scratch slot assigned to this expert under a compact partial
    /// lease on `Placer::Bank` (`None` uses direct-mapped `expert % lw`).
    scratch_slot: Option<usize>,
}

impl ColdSlot {
    fn has_scratch(&self) -> bool {
        matches!(self.stage, ColdStage::Claimed | ColdStage::Scheduled(_))
    }

    fn round(&self) -> Option<u32> {
        match self.stage {
            ColdStage::Scheduled(round) => Some(round),
            ColdStage::Assigned | ColdStage::Claimed => None,
        }
    }

    fn is_deferred(&self) -> bool {
        matches!(self.read, ColdRead::Deferred)
    }

    fn failure(&self) -> Option<&str> {
        match &self.read {
            ColdRead::Failed(reason) => Some(reason.as_str()),
            ColdRead::Deferred | ColdRead::Active => None,
        }
    }
}

/// Per-expert state within a pass set.
#[derive(Default)]
enum SetSlot {
    /// Not routed by any ingested request in this pass set.
    #[default]
    Unrouted,
    /// Routed in this pass set as a hit (read from bank/store).
    Hit,
    /// Routed in this pass set as a cold expert, read into its scratch slot.
    Cold(ColdSlot),
}

impl SetSlot {
    fn cold(&self) -> Option<&ColdSlot> {
        match self {
            Self::Cold(cold) => Some(cold),
            Self::Unrouted | Self::Hit => None,
        }
    }

    fn is_cold(&self) -> bool {
        self.cold().is_some()
    }

    fn reader(&self) -> Option<Step> {
        self.cold().map(|cold| cold.reader)
    }

    fn has_scratch(&self) -> bool {
        self.cold().is_some_and(ColdSlot::has_scratch)
    }

    fn round(&self) -> Option<u32> {
        self.cold().and_then(ColdSlot::round)
    }

    fn is_deferred(&self) -> bool {
        self.cold().is_some_and(ColdSlot::is_deferred)
    }

    fn failure(&self) -> Option<&str> {
        self.cold().and_then(ColdSlot::failure)
    }

    fn is_failed(&self) -> bool {
        self.failure().is_some()
    }

    fn ring_slot(&self) -> Option<usize> {
        self.cold().and_then(|cold| cold.ring_slot)
    }

    fn scratch_slot(&self, expert: usize, lw: usize) -> usize {
        self.cold()
            .and_then(|cold| cold.scratch_slot)
            .unwrap_or(expert % lw)
    }
}

/// One pass set of a tier: its chain-place range and per-expert state.
/// When `windows == 1`, the whole group forms a single pass set; when
/// `windows > 1`, each pass set has its own expert state so requests in
/// `set > open_set` ingest immediately and pipeline NVMe reads into free
/// conveyor records while `open_set` is still running.
struct PassSet {
    range: std::ops::Range<usize>,
    experts: Vec<SetSlot>,
}

impl PassSet {
    fn new(range: std::ops::Range<usize>, experts: usize) -> Self {
        Self { range, experts: (0..experts).map(|_| SetSlot::Unrouted).collect() }
    }

    fn assign(&mut self, expert: usize, reader: Step, carried: bool) {
        self.experts[expert] = SetSlot::Cold(ColdSlot {
            reader,
            stage: ColdStage::Assigned,
            read: if carried { ColdRead::Active } else { ColdRead::Deferred },
            ring_slot: None,
            scratch_slot: None,
        });
    }

    fn set_ring_slot(&mut self, layer: usize, expert: usize, slot: usize) {
        let SetSlot::Cold(cold) = &mut self.experts[expert] else {
            panic!("expert {expert} of layer {layer} assigned ring slot {slot} without a cold reader");
        };
        cold.ring_slot = Some(slot);
    }

    fn set_scratch_slot(&mut self, layer: usize, expert: usize, slot: usize) {
        let SetSlot::Cold(cold) = &mut self.experts[expert] else {
            panic!("expert {expert} of layer {layer} assigned scratch slot {slot} without a cold reader");
        };
        cold.scratch_slot = Some(slot);
    }

    fn claim_scratch(&mut self, layer: usize, expert: usize) {
        let SetSlot::Cold(cold) = &mut self.experts[expert] else {
            panic!("expert {expert} of layer {layer} claimed scratch without a cold reader");
        };
        if matches!(cold.stage, ColdStage::Assigned) {
            cold.stage = ColdStage::Claimed;
        }
    }

    fn schedule_round(&mut self, layer: usize, expert: usize, round: u32) {
        let SetSlot::Cold(cold) = &mut self.experts[expert] else {
            panic!("expert {expert} of layer {layer} scheduled in round {round} without a cold reader");
        };
        assert!(cold.has_scratch(), "expert {expert} of layer {layer} scheduled in round {round} without scratch");
        cold.stage = ColdStage::Scheduled(round);
    }

    fn mark_active(&mut self, layer: usize, expert: usize) {
        let SetSlot::Cold(cold) = &mut self.experts[expert] else {
            panic!("expert {expert} of layer {layer} marked active without a cold reader");
        };
        cold.read = ColdRead::Active;
    }

    fn mark_tiered(&mut self, layer: usize, expert: usize) {
        let SetSlot::Cold(cold) = &mut self.experts[expert] else {
            panic!("expert {expert} of layer {layer} marked tiered without a cold reader");
        };
        assert!(cold.has_scratch(), "expert {expert} of layer {layer} marked tiered without scratch");
        cold.read = ColdRead::Active;
    }

    fn fail_read(&mut self, expert: usize, reason: String, shared: &Shared) {
        if let SetSlot::Cold(cold) = &mut self.experts[expert] {
            shared.steps.fail(cold.reader, reason.clone());
            cold.read = ColdRead::Failed(reason);
        }
    }
}

/// A layer's scratch tier contents: every expert of layer `layer` that
/// group `group`'s steps routed to (`group_routes[e]`, their choices of expert
/// `e`), whose cold ones their requests fill per pass set (`sets`). The
/// device's tier holds one layer's window at a time, filled by the layer's
/// backs; the host holds the layer served and the next, whose requests are
/// taken meanwhile, each until the device is past the layer (`Scratch::advance`).
struct Tier {
    group: Step,
    layer: usize,
    layer_window: usize,
    windows: u64,
    sets: Vec<PassSet>,
    /// Group-wide routing summary for each expert at this layer.
    group_routes: Vec<Option<GroupRoute>>,
    /// The pass set whose `windows` tables are currently active on the device.
    open_set: usize,
    /// Next unserved `(set, window, place)` in device order; `None` once
    /// every pass set's slots have been dispatched.
    cursor: Option<(usize, u64, usize)>,
    /// The requests taken, one per chain place in step order, until served.
    taken: usize,
    /// Number of `(place, window)` requests that have finished serving (or
    /// failed/unarrived) at this tier. Once `served_windows == total_windows()`,
    /// this tier will make no further `ScratchRing` allocations, so later
    /// layers may safely pipeline into `ScratchRing`.
    served_windows: usize,
    places: Vec<Option<Request>>,
    seeds: Option<Vec<(usize, BankRecord)>>,
    /// Bitmap of experts uncached (neither in VRAM nor HostTier) when this
    /// tier was first published; paired with `group_routes` so empirical
    /// `p_tail` is computed over the exact same initially-cold set and is
    /// completely invariant to speculative issue, adoption, or eviction.
    initial_cold: Vec<bool>,
    /// Whether this tier's `(routed_cold, total_cold)` has been folded into
    /// `Scratch`'s group-scoped cold-tail hit rate accumulators.
    tail_recorded: bool,
}

/// The active prompt group's lease on `lender`'s lent host records (`0..lent`):
/// a demand-derived sorted subset (`Some`) or the full lent zone (`None`).
#[derive(Clone, Copy)]
struct Lease<'a> {
    lender: usize,
    records: Option<&'a [u32]>,
}

impl Lease<'_> {
    /// Whether `record` is named by this lease (in the demand-derived subset,
    /// or within `0..lent` for a full lease).
    fn names(&self, record: u32, lent: u32) -> bool {
        match self.records {
            Some(subset) => subset.binary_search(&record).is_ok(),
            None => record < lent,
        }
    }

    /// Whether `record` of `group` is held by this lease: only `self.lender`'s
    /// host records are leased, either already claimed in `directory` (which
    /// tracks active ownership of both core `[0, seeded_from)` and bulk-extension
    /// `[seeded_from, lent)` records) or named within the core lent range
    /// `0..seeded_from`.
    fn holds(&self, group: usize, record: u32, directory: &Directory) -> bool {
        if group != self.lender {
            return false;
        }
        if directory.lent_claimed(group, HostRecord(record)) {
            return true;
        }
        let seeded_from = directory.host_seeded_from(group);
        record < seeded_from && self.names(record, seeded_from)
    }
}

/// The record step `step`'s pass reads `layer`'s `expert` in, as the device
/// resolves its map: a hit, none where it reads it from its scratch slot.
/// Never a record leased to the step's group: a group's lease takes its
/// leased records before it takes a hit, unmapping what they held from its
/// first step, and nothing maps into one while it holds it; beside a host
/// tier the bank's records assert it (`BankRecords::resolve`), on the one
/// store unleased records in `0..lent` (and every record of non-lender groups)
/// remain resident hits while leased records of the lender are asserted absent.
fn mapped_hit(core: &Core, layer: usize, expert: usize, step: Step) -> bool {
    match core.extents.placer {
        crate::planning::Placer::Tier => core.directory.resolve(core.stack(layer), expert, step).is_some(),
        crate::planning::Placer::Bank => core.layers[layer].map.resolve(expert, step).is_some(),
    }
}

fn hit(core: &Core, layer: usize, expert: usize, step: Step, lease: Lease<'_>) -> Option<usize> {
    match core.extents.placer {
        crate::planning::Placer::Tier => core.directory.resolve(core.stack(layer), expert, step).map(BankRecord::index),
        crate::planning::Placer::Bank => {
            let record = core.layers[layer].map.resolve(expert, step)?;
            let group = core.layers[layer].group;
            let idx = u32::try_from(record).expect("record fits u32");
            assert!(
                !lease.holds(group, idx, &core.directory),
                "step {step} resolves expert {expert} of layer {layer} (group {group}, lender {}) in leased lent record {record}",
                lease.lender,
            );
            Some(record)
        }
    }
}

/// Whether a prompt group's cold expert can come from the host tier: only
/// where the device places from one, whose tier copy reads it. On the one
/// store no tier copy binds (`BankBinding::tier` is none), and a landing
/// into the store is mapped past every step already begun, so its rounds
/// read each cold expert from the file, even one the store keeps by now.
fn copies_from_tier(core: &Core) -> bool {
    core.extents.placer == crate::planning::Placer::Tier
}

impl Tier {
    fn total_windows(&self) -> usize {
        self.sets.last().map_or(0, |set| set.range.end) * self.windows as usize
    }

    fn all_served(&self) -> bool {
        self.served_windows >= self.total_windows()
    }

    fn set_of(&self, place: usize) -> usize {
        self.sets
            .iter()
            .position(|set| set.range.contains(&place))
            .unwrap_or_else(|| panic!("place {place} outside every pass set of layer {}", self.layer))
    }

    fn decay_routes(&mut self, decay: f64) {
        if !(decay.is_finite() && (0.0..1.0).contains(&decay)) {
            return;
        }
        for route in self.group_routes.iter_mut().flatten() {
            route.pe_weight *= decay;
        }
    }

    fn record_route(&mut self, expert: usize, count: u32, sequence: Step) {
        match &mut self.group_routes[expert] {
            Some(route) => {
                route.count += count;
                route.pe_weight += f64::from(count);
                route.last = sequence;
            }
            None => {
                self.group_routes[expert] = Some(GroupRoute {
                    count,
                    pe_weight: f64::from(count),
                    last: sequence,
                });
            }
        }
    }

    /// Sort key for ascending `pe128` wave ordering (coldest experts first,
    /// hottest prompt-end experts in the final wave).
    fn pe_weight_bits(&self, expert: usize) -> u64 {
        self.group_routes[expert].map_or(0, |route| route.pe_weight.max(0.0).to_bits())
    }

    /// Prompt-end recency-weighted routing tuples `(expert, pe_count, last)`
    /// for `Directory::seed_with`: preserves the exact `pe128` relative
    /// distribution while matching the unweighted total choice count so
    /// `Reuse::prompt_seed_weight` sees the true prompt sample size.
    fn pe_routed(&self) -> Vec<(usize, u32, Step)> {
        let raw_total: f64 = self
            .group_routes
            .iter()
            .filter_map(|r| r.map(|route| f64::from(route.count)))
            .sum();
        let pe_total: f64 = self
            .group_routes
            .iter()
            .filter_map(|r| r.map(|route| route.pe_weight))
            .sum();
        let scale = if pe_total > 0.0 { raw_total / pe_total } else { 1.0 };
        self.group_routes
            .iter()
            .enumerate()
            .filter_map(|(expert, route)| {
                route.map(|route| {
                    let scaled = (route.pe_weight * scale).round().clamp(1.0, f64::from(u32::MAX)) as u32;
                    (expert, scaled, route.last)
                })
            })
            .collect()
    }

    /// The pass set that currently owns `expert`'s active conveyor state, if any.
    fn active_set(&self, expert: usize) -> Option<usize> {
        self.sets
            .iter()
            .rposition(|set| matches!(set.experts[expert], SetSlot::Cold(ColdSlot { read: ColdRead::Active, .. })))
    }

    fn fail_read(&mut self, expert: usize, reason: String, shared: &Shared) {
        if let Some(set_idx) = self.active_set(expert) {
            self.sets[set_idx].fail_read(expert, reason, shared);
        }
    }

    fn deferred_experts(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.sets.iter().enumerate().flat_map(|(set_idx, set)| {
            set.experts
                .iter()
                .enumerate()
                .filter_map(move |(expert, slot)| slot.is_deferred().then_some((set_idx, expert)))
        })
    }

    fn failed_experts(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.sets.iter().enumerate().flat_map(|(set_idx, set)| {
            set.experts
                .iter()
                .enumerate()
                .filter_map(move |(expert, slot)| slot.is_failed().then_some((set_idx, expert)))
        })
    }

    /// Where `(set_idx, expert)` lies in the device's order of the tier's
    /// experts: by pass set, then by scratch window (`expert / layer_window`),
    /// then by the step that reads it, then by the round that lists it (a
    /// request's experts all unlisted until it is served); one no step reads
    /// lies after every other.
    fn order(&self, set_idx: usize, expert: usize) -> (usize, bool, usize, Option<Step>, Option<u32>) {
        let slot = &self.sets[set_idx].experts[expert];
        (
            set_idx,
            !slot.is_cold(),
            expert / self.layer_window,
            slot.reader(),
            slot.round(),
        )
    }

    /// Advance the tier's service cursor to the next `(set, window, place)`.
    fn advance_cursor(&mut self) {
        let Some((set, window, place)) = self.cursor else {
            return;
        };
        let range = &self.sets[set].range;
        self.cursor = if place + 1 < range.end {
            Some((set, window, place + 1))
        } else if window + 1 < self.windows {
            Some((set, window + 1, range.start))
        } else if let Some(next) = self.sets.get(set + 1) {
            Some((set + 1, 0, next.range.start))
        } else {
            None
        };
    }
}

/// A request's cold experts, `cold` in the order they are ready, composed
/// into rounds of `round_records` in that order, but that an expert whose
/// slot carries another of them (`borrowers`, by `cold`'s place:
/// `Scratch::lendable_slot`) goes in a round after that borrower's, which
/// converts it out of the slot first. Only where a round cannot be filled
/// otherwise does such an expert join its borrower's round, whose answer
/// then has the borrower yield the slot (`Scratch::reclaim_slots`).
fn compose_rounds(cold: &[usize], borrowers: &[Option<usize>], round_records: usize) -> Vec<usize> {
    let mut placed = vec![false; cold.iter().max().map_or(0, |&expert| expert + 1)];
    let mut composed = Vec::with_capacity(cold.len());
    let mut rest = cold.iter().copied().zip(borrowers.iter().copied()).collect::<Vec<_>>();
    while !rest.is_empty() {
        let size = round_records.min(rest.len());
        let (mut round, mut blocked) = (Vec::with_capacity(size), Vec::new());
        for &(expert, borrower) in &rest {
            match borrower.is_none_or(|other| placed[other]) {
                true if round.len() < size => round.push(expert),
                true => {}
                false => blocked.push(expert),
            }
        }
        round.extend(blocked.iter().take(size - round.len()));
        for &expert in &round {
            placed[expert] = true;
        }
        rest.retain(|&(expert, _)| !placed[expert]);
        composed.extend(round);
    }
    composed
}

/// Fail step `sequence`'s scratch requests: the failure is recorded, then
/// published in every lane of its slot not yet answered at every streamed
/// layer, the request's and each round's (the last round's among them,
/// which its seed commit reads). A failed step runs on unparked, so every
/// wait of it is over: its round at a later layer may arrive after the
/// device is past that layer for the group's other steps, when the layer's
/// tier, and the request it held, have gone (`Scratch::advance`), and only
/// this answer, given before the request, ends that wait. An answer only
/// moves forward and a failure is final, so a later serve of the step's
/// request changes none.
pub(super) fn fail(core: &Core, shared: &Shared, sequence: Step, reason: String) {
    shared.transport.fail_prefill_step(sequence, reason.clone());
    shared.steps.fail(sequence, reason);
    for layer in &core.layers {
        let scratch = &layer.scratch;
        for lane in 0..scratch.table().lanes() {
            scratch.answer(sequence, lane, true);
        }
    }
    shared.parks.settle();
}

/// The scratch requests taken and served, the tiers and the conveyor.
pub(super) struct Scratch {
    /// Per layer, the last request taken.
    published: Vec<Step>,
    /// Each chain place's scratch flags. A layer's round landing lists and
    /// its tier and seed lists are its own (`Layer::rounds`,
    /// `Layer::tiered`, `Layer::seeds`).
    flags: Vec<Words>,
    /// The tiers of the layers a group's requests were taken at and the
    /// device is not yet past: the layer served and the next, at most.
    tiers: Vec<Tier>,
    /// The host tier records the group's tier copies read, (layer, record),
    /// held until the device is past the group (non-DMA path).
    held: Vec<(usize, HostRecord)>,
    /// Compact FIFO ring allocator over `0..lent` for `tier_copy_dma`, owning
    /// generation-scoped `ScratchRing` slot leases, `Copies` batch tickets,
    /// `HostRecord` source pins, and GPU reader fences.
    ring: ScratchRing,
    /// Layers whose tier was retired by `Scratch::advance` while a generation
    /// for that layer still had live GPU readers; `WindowTable` is reset as
    /// soon as `self.ring.has_live_layer(layer)` becomes `false`.
    pending_window_resets: BTreeSet<usize>,
    /// Shared `Copies` queue handle for posting `TransferPriority::PrefillFill`.
    copier: Option<Copier>,
    /// Optional non-spinning GPU prefill converter (`routed_round` on
    /// `NativeQueue::Fill`) for discrete CUDA `tier_copy_dma`.
    converter: Option<Arc<dyn crate::experts::gpu_convert::PrefillConverter>>,
    /// In-flight `routed_round` batches on `NativeQueue::Fill`. Each entry
    /// pins its raw `Conveyor` records until `completion.wait()` returns `Ok(())`.
    in_flight_gpu_converts: Vec<InFlightGpuConvert>,
    /// In-flight async D2H `ScratchRing -> HostTier` warming batches on `Copies`
    /// (`TransferPriority::WriteBack`), whose `HostTier` records stay `Landing`
    /// (non-readable) until their D2H ticket completes cleanly.
    in_flight_d2h_warms: Vec<InFlightD2hWarm>,
    /// Demand-derived subset of `0..lent` leased for the active prompt group on
    /// `Placer::Bank` (`None` = full `0..lent` lease).
    lease_records: Option<Vec<u32>>,
    /// Sorted lent record indices added to `lease_records` mid-group (after
    /// `self.tiers` became non-empty) by [`Self::claim_scratch`]: records that
    /// remained unleased and resident-readable while live steps of the active
    /// group executed, so `HostRecords::lease_records` defers any `Host::Kept`
    /// member into `Host::Pending` until those live steps retire.
    extended_lease_records: Vec<u32>,
    /// Whether the active `Placer::Bank` partial lease remaps cold experts into
    /// compact scratch slots `0..k` instead of direct-mapped `expert % lw`
    /// (preventing small misses across layers from colliding across all `0..lent`).
    compact_scratch: bool,
    /// Per-`(group, layer)` bitmaps of experts already attempted by proactive
    /// cross-layer prefill lookahead in [`Self::convey`]: guarantees each
    /// expert is prefetched at most once per `(group, layer)` even if active
    /// demand later reclaims its conveyor record.
    pillar_c_attempted: Option<(Step, BTreeMap<usize, Vec<bool>>)>,
    /// Per-request generation-matched proactive cross-layer prefill tracking:
    /// `proactive_live` holds every `(layer, expert)` currently in the conveyor
    /// from a proactive read of the active group, so `issued == adopted + evicted + unused`
    /// holds as an exact conservation identity once the group retires;
    /// `proactive_evicted_keys` tracks evicted proactive `(layer, expert)` keys
    /// within the active group to count exact evicted-then-demand-reread hits
    /// and bytes.
    proactive_live: HashSet<(usize, usize)>,
    proactive_evicted_keys: HashSet<(usize, usize)>,
    proactive_issued: u64,
    proactive_adopted: u64,
    proactive_evicted: u64,
    proactive_unused: u64,
    proactive_evicted_reread: u64,
    proactive_evicted_reread_bytes: u64,
    /// Causal group-scoped cold-tail routing accumulators across completed
    /// layers: `tail_routed_cold / tail_total_cold` measures the empirical
    /// fraction of uncached experts actually routed so skewed high-residency
    /// cold tails never trigger wasteful full-layer sweeps.
    tail_routed_cold: u64,
    tail_total_cold: u64,
    conveyor_peak_reading: usize,
    conveyor_peak_held: usize,
    conveyor_peak_listed: usize,
    conveyor_min_free: usize,
    conveyor_no_free_stalls: u64,
    blocked_demand_since: Option<Instant>,
    blocked_demand_ms: f64,
    underfed_ssd_since: Option<Instant>,
    underfed_ssd_ms: f64,
    pub(super) conveyor: Conveyor,
}

/// A request taken, from its taking until its last round is answered or it
/// fails, as the request service carries it, never waiting: arriving until
/// its round 0 does, then served.
pub(super) enum Pending {
    /// Taken at its point from its chain place, its window's round 0 not yet arrived.
    Arriving { at: At, place: usize, window: u64 },
    Served(Serve),
}

impl Pending {
    /// Where it is, for the exchange's watchdog: its step, place, window and
    /// stage, and of its rounds the one served now, what it awaits and
    /// since when.
    pub(super) fn describe(&self) -> String {
        match self {
            Self::Arriving { at, place, window } => {
                format!("step {} place {place} window {window} arriving (round 0 not yet requested)", at.point.sequence)
            }
            Self::Served(Serve { at, place, window, arrived, stage, .. }) => {
                let stage = match stage {
                    RequestStage::Arrived { request } => format!("arrived (cold {:?})", request.cold),
                    RequestStage::Awaiting(opened) => match &opened.ring_slots {
                        Some(entries) => {
                            let unposted: Vec<usize> = entries.iter().filter(|&&(_, _, p)| !p).map(|&(e, _, _)| e).collect();
                            format!(
                                "awaiting landings and the scratch for {:?} (ring_slots {}/{} posted, unposted {:?})",
                                opened.cold,
                                entries.len() - unposted.len(),
                                entries.len(),
                                unposted,
                            )
                        }
                        None => format!("awaiting landings and the scratch for {:?} (ring_slots None)", opened.cold),
                    },
                    RequestStage::Rounds(rounds) => format!(
                        "round {} of {}, cold {:?}, tiered {:?}, waiting {:?}, failure {:?}",
                        rounds.round,
                        rounds.rounds,
                        rounds.cold,
                        rounds.tiered,
                        rounds.waited.elapsed(),
                        rounds.failure
                    ),
                };
                format!("step {} place {place} window {window} arrived {:?} ago, {stage}", at.point.sequence, arrived.elapsed())
            }
        }
    }
}

/// A request window whose round 0 arrived, being served ([`Scratch::carry`]).
pub(super) struct Serve {
    at: At,
    place: usize,
    set_index: usize,
    window: u64,
    set: std::ops::Range<usize>,
    next_set_start: Option<usize>,
    /// When its round 0 arrived.
    arrived: Instant,
    stage: RequestStage,
}

/// Where a served request is, each stage waiting on its own events.
enum RequestStage {
    /// Its round 0 arrived.
    Arrived { request: Request },
    /// Opened (and seeded, by a group's last step): its cold experts a read
    /// ahead lands into the host tier are awaited, then its rounds fixed.
    Awaiting(Opened),
    /// Its rounds, one at a time, each answered once its experts are whole.
    Rounds(Rounds),
}

/// Outcome of one non-blocking step of [`Scratch::serve_async_dma`].
enum AsyncServe {
    Done,
    Waiting(bool),
}

/// One in-flight non-spinning GPU prefill conversion batch (`routed_round` on
/// `NativeQueue::Fill`). Raw `Conveyor` records stay held until `completion`
/// retires cleanly.
struct InFlightGpuConvert {
    generation: ScratchGenId,
    layer: usize,
    /// `(expert, ring_slot, reader_step)` pairs converted in this batch.
    experts: Vec<(usize, usize, Option<Step>)>,
    completion: Box<dyn crate::experts::gpu_convert::GpuConvertCompletion>,
}

/// One in-flight async D2H `ScratchRing -> HostTier` warming batch on `Copies`
/// (`LINK_D2H`), keeping `ScratchRing` pinned via `generation` and `HostTier`
/// records non-readable (`Landing`) until `ticket` completes cleanly.
struct InFlightD2hWarm {
    ticket: u64,
    generation: ScratchGenId,
    layer: usize,
    experts: Vec<(usize, crate::experts::host_records::Grant, Option<Step>)>,
}

/// A request opened ([`RequestStage::Awaiting`]).
struct Opened {
    routed: Vec<usize>,
    hits: Vec<(usize, usize)>,
    cold: Vec<usize>,
    /// On `tier_copy_dma`, the generation-scoped reservation token for this
    /// `(group, layer, set_start, window)`.
    pass_key: Option<PassKey>,
    /// On `tier_copy_dma`, `(expert, ring_slot, posted)` entries allocated once
    /// `ScratchRing` capacity is reserved for this pass. Streaming partial DMA
    /// batches as cold experts land in `HostTier` prevents pinning all `cold`
    /// records simultaneously when `host_slots < cold.len()`.
    ring_slots: Option<Vec<(usize, usize, bool)>>,
    /// Latest `NativeQueue::Fill` `TransferSync` produced by GPU `routed_round`
    /// batches for this `(layer, sequence, window)` pass.
    gpu_fill_sync: Option<seismic::TransferSync>,
    /// `Copies` tickets posted by THIS `(layer, sequence, window)` with
    /// `publish_sync == false` (partial streaming batches whose `TransferSync`
    /// was not published to `ExpertTransport`). Cleared when a subsequent
    /// `publish_sync == true` batch on the same FIFO queue supersedes them.
    unpublished_copies: Vec<u64>,
}

/// A request's rounds ([`RequestStage::Rounds`]): its cold experts read from the
/// file, a round's records at a time; those the host tier keeps whole,
/// which the tier copy after round 0 reads; the round served now, since
/// `waited`; and what it counts.
struct Rounds {
    hits: Vec<(usize, usize)>,
    cold: Vec<usize>,
    tiered: Vec<usize>,
    rounds: u64,
    round: u64,
    /// The experts of round `round` appended to its landing list so far,
    /// in landing order.
    appended: Vec<usize>,
    waited: Instant,
    served: RequestCost,
    took: GroupLayer,
    seeded: u64,
    failure: Option<String>,
}

impl Scratch {
    pub(super) fn new(
        layers: usize,
        flags: Vec<Words>,
        conveyor: Conveyor,
        copier: Option<Copier>,
        converter: Option<Arc<dyn crate::experts::gpu_convert::PrefillConverter>>,
    ) -> Self {
        Self {
            published: vec![0; layers],
            flags,
            tiers: Vec::new(),
            held: Vec::new(),
            ring: ScratchRing::default(),
            pending_window_resets: BTreeSet::new(),
            copier,
            converter,
            in_flight_gpu_converts: Vec::new(),
            in_flight_d2h_warms: Vec::new(),
            lease_records: None,
            extended_lease_records: Vec::new(),
            compact_scratch: false,
            pillar_c_attempted: None,
            proactive_live: HashSet::new(),
            proactive_evicted_keys: HashSet::new(),
            proactive_issued: 0,
            proactive_adopted: 0,
            proactive_evicted: 0,
            proactive_unused: 0,
            proactive_evicted_reread: 0,
            proactive_evicted_reread_bytes: 0,
            tail_routed_cold: 0,
            tail_total_cold: 0,
            conveyor_peak_reading: 0,
            conveyor_peak_held: 0,
            conveyor_peak_listed: 0,
            conveyor_min_free: usize::MAX,
            conveyor_no_free_stalls: 0,
            blocked_demand_since: None,
            blocked_demand_ms: 0.0,
            underfed_ssd_since: None,
            underfed_ssd_ms: 0.0,
            conveyor,
        }
    }

    #[cfg(test)]
    pub(super) fn lease_records_len_for_test(&self) -> Option<usize> {
        self.lease_records.as_ref().map(Vec::len)
    }

    #[cfg(test)]
    pub(super) fn compact_scratch_for_test(&self) -> bool {
        self.compact_scratch
    }

    /// Take and reset the per-request generation-matched proactive prefill
    /// counters `(issued, adopted, evicted, unused, evicted_reread, evicted_reread_bytes)`.
    pub(super) fn take_proactive_summary(&mut self) -> (u64, u64, u64, u64, u64, u64) {
        let unused = self.proactive_unused + self.proactive_live.len() as u64;
        self.proactive_live.clear();
        self.proactive_evicted_keys.clear();
        let out = (
            self.proactive_issued,
            self.proactive_adopted,
            self.proactive_evicted,
            unused,
            self.proactive_evicted_reread,
            self.proactive_evicted_reread_bytes,
        );
        self.proactive_issued = 0;
        self.proactive_adopted = 0;
        self.proactive_evicted = 0;
        self.proactive_unused = 0;
        self.proactive_evicted_reread = 0;
        self.proactive_evicted_reread_bytes = 0;
        out
    }

    /// The bank holds `flags`, each place's, from now: between flights,
    /// every step retired, so no tier holds a request.
    pub(super) fn place(&mut self, flags: Vec<Words>) {
        self.flags = flags;
    }

    /// Layer `layer`'s earliest request published and not yet taken, at its
    /// chain place ([`Self::publish`] takes it): none while every one is, is
    /// of a step ended (read now: steps end beside the request service; one
    /// a device error ended, which no launch waits for), or a step before it
    /// in its group is not yet taken there. A group's chain places are its
    /// steps in order, so the next is the tier's next place at the layer, or
    /// the first of a later group.
    pub(super) fn published(&self, core: &Core, shared: &Shared, layer: usize, layers: usize) -> Option<(usize, At)> {
        let live = shared.steps.live();
        let visible_end = shared.parks.scratch_visible_end(layer, core.extents.tier_copy_dma, live.end);
        let start = live.start.max(self.published[layer] + 1);
        if start >= visible_end {
            return None;
        }
        let tier = self.tiers.iter().find(|tier| tier.layer == layer);
        let scratch = &core.layers[layer].scratch;
        let sequence = scratch.earliest_requested(start..visible_end, constants::SCRATCH_ASK, |step| !shared.steps.ended(step))?;
        let at = shared.steps.at(sequence, layer, layers);
        let place = usize::try_from(sequence - at.point.group).expect("a group's places");
        let taken = match tier {
            Some(tier) if tier.group == at.point.group => tier.taken,
            _ => shared.steps.first_place_of(at.point.group, layer),
        };
        (place == taken).then_some((place, at))
    }

    /// The conveyor's group and each scratch tier, for the exchange's
    /// watchdog: its group and layer, the requests taken, whether open, the
    /// experts deferred and failed, and where each of its routed experts
    /// is on its way into the conveyor.
    pub(super) fn describe(&self) -> String {
        let tiers = self
            .tiers
            .iter()
            .map(|tier| {
                let mut ways = [0usize; 4];
                for (expert, _) in tier.group_routes.iter().enumerate().filter(|(_, route)| route.is_some()) {
                    ways[match self.conveyor.state(tier.layer, expert) {
                        None => 0,
                        Some(State::Reading { .. }) => 1,
                        Some(State::Held { .. }) => 2,
                        Some(State::Listed { .. }) => 3,
                    }] += 1;
                }
                format!(
                    "group {} layer {}: taken {}, served {}/{}, sets {}, open_set {}, lw {}, deferred {:?}, failed {:?}, routed (none, reading, held, listed) {ways:?}",
                    tier.group,
                    tier.layer,
                    tier.taken,
                    tier.served_windows,
                    tier.total_windows(),
                    tier.sets.len(),
                    tier.open_set,
                    tier.layer_window,
                    tier.deferred_experts().collect::<Vec<_>>(),
                    tier.failed_experts().collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        let ring_leases: Vec<_> = self
            .ring
            .in_flight
            .iter()
            .map(|l| (l.generation.0, l.pass.layer, l.pass.set_start, l.pass.window, l.count, l.released))
            .collect();
        format!(
            "conveyor serving {:?}; ring {}/{} (leases {:?}, pending_resets {:?}); scratch tiers [{}]",
            self.conveyor.serving,
            self.ring.used,
            self.ring.capacity,
            ring_leases,
            self.pending_window_resets,
            tiers.join("; ")
        )
    }

    /// Whether the active prompt group is currently mid-group under a compact
    /// partial lease (preserving unleased `Host::Kept` records inside `0..lent`
    /// once at least one tier is open, so earlier steps `< serving.group.first()`
    /// are never starved of refill slots).
    pub(super) fn has_compact_lease(&self) -> bool {
        self.conveyor.serving.is_some() && self.compact_scratch && !self.tiers.is_empty()
    }

    /// Snapshot of `published[layer]`, `SCRATCH_ASK` request words, per-layer
    /// `ROUND_LANE` request/answer counts, and `POLICY_WHOLE` across active
    /// tiers (plus adjacent layers) for `SIGUSR1` / watchdog reports.
    pub(super) fn describe_tables(&self, core: &Core) -> String {
        let Some(serving) = self.conveyor.serving else {
            return String::from("scratch tables []");
        };
        let mut layers: Vec<usize> = self.tiers.iter().map(|t| t.layer).collect();
        if let Some(&min_layer) = layers.iter().min() {
            if min_layer > 0 {
                layers.push(min_layer - 1);
            }
        }
        if let Some(&max_layer) = layers.iter().max() {
            if max_layer + 1 < core.layers.len() {
                layers.push(max_layer + 1);
            }
        }
        layers.sort_unstable();
        layers.dedup();
        let first = serving.group.first();
        let last = serving.group.last();
        let entries: Vec<String> = layers
            .into_iter()
            .filter_map(|layer| {
                let l = core.layers.get(layer)?;
                let asks: Vec<u64> = (first..=last)
                    .filter(|&seq| l.scratch.requested(seq, constants::SCRATCH_ASK))
                    .collect();
                let missing: Vec<(u64, u64)> = (first..=last)
                    .filter(|seq| !asks.contains(seq))
                    .map(|seq| (seq, l.scratch.request_of(seq, constants::SCRATCH_ASK)))
                    .collect();
                let shape = l.scratch.table();
                let slots = shape.slots();
                let lanes = shape.lanes();
                let (mut round_req, mut round_ans) = (0u64, 0u64);
                if slots > 0 {
                    for seq in first..=last {
                        let slot = seq % slots;
                        for lane in constants::ROUND_LANE(0)..lanes {
                            let (req, ans) = l.scratch.held(slot, lane);
                            if req == seq {
                                round_req += 1;
                            }
                            if (ans & !crate::experts::exchange::FAILED) == seq {
                                round_ans += 1;
                            }
                        }
                    }
                }
                let whole = l.policy.load(constants::POLICY_WHOLE as usize);
                Some(format!(
                    "layer {layer}: pub={}, asks={asks:?}, missing_req={missing:?}, rounds={round_req}/{round_ans}, whole={whole}",
                    self.published[layer]
                ))
            })
            .collect();
        let flags_nz: Vec<usize> = self
            .flags
            .iter()
            .take(serving.group.steps() as usize)
            .map(|w| (0..core.extents.widest).filter(|&e| w.load(e) > 0).count())
            .collect();
        format!("scratch tables [{}]; flags_nz={flags_nz:?}", entries.join("; "))
    }

    /// The highest layer a request of group `group` (its first step) was
    /// taken at, whose hits are decided; none before its first. No later
    /// group may have begun: its requests would count as the group's.
    pub(super) fn decided(&self, group: Step) -> Option<usize> {
        self.published.iter().rposition(|&sequence| sequence >= group)
    }

    /// Whether a request of group `group` taken at `layer` routed `expert`:
    /// its later steps' passes then resolve it as the first one's did,
    /// reading a hit where that one's was, whose record must hold it for
    /// every step of the group. Only while the device is not past the layer
    /// (its tier kept, `Self::advance`): past it, none of the group's passes
    /// reads the layer again.
    pub(super) fn routed(&self, group: Step, layer: usize, expert: usize) -> bool {
        self.tiers.iter().any(|tier| (tier.group, tier.layer) == (group, layer) && tier.group_routes[expert].is_some())
    }

    /// Whether the conveyor still clears the group the device is past: no
    /// later group's request is taken before ([`Self::clear_past`]).
    pub(super) fn clearing(&self) -> bool {
        self.conveyor.serving.is_some_and(|serving| serving.past)
            || !self.in_flight_gpu_converts.is_empty()
            || !self.in_flight_d2h_warms.is_empty()
    }

    /// Whether the conveyor holds any NVMe-read expert awaiting a `HostTier`
    /// landing claim (used under `tier_copy_dma` to reclaim host-tier slots
    /// even when `refill_short()` is gated by VRAM holdings or graces).
    pub(super) fn has_held_demand(&self) -> bool {
        !self.conveyor.held_without_landing().is_empty()
    }

    /// Layer `layer`'s next `(place, window, step)` taken and not yet served,
    /// in `(set, window, place)` device order, left in its tier until its
    /// last window is taken; none while there is none, those of steps ended
    /// (read now) dropped.
    pub(super) fn unserved(&mut self, shared: &Shared, layer: usize) -> Option<(usize, u64, Step)> {
        let index = self.tiers.iter().position(|tier| tier.layer == layer)?;
        loop {
            let (set_index, window, place) = self.tiers[index].cursor?;
            let set = self.tiers[index].sets[set_index].range.clone();
            assert!(set.contains(&place), "cursor place {place} outside set {set:?}");
            if place >= self.tiers[index].taken {
                return None;
            }
            let Some(sequence) = self.tiers[index].places[place].as_ref().map(|request| request.sequence) else {
                self.tiers[index].advance_cursor();
                if place + 1 == set.end {
                    let group = self.tiers[index].group;
                    self.ring.finish_active_producer(group, layer, set.start, window);
                }
                continue;
            };
            if !shared.steps.ended(sequence) {
                return Some((place, window, sequence));
            }
            self.tiers[index].places[place] = None;
            self.tiers[index].advance_cursor();
            if place + 1 == set.end {
                let group = self.tiers[index].group;
                self.ring.finish_active_producer(group, layer, set.start, window);
            }
        }
    }

    /// Advance tier `index`'s `open_set` to `target_set` when the device
    /// arrives at `target_set` window 0, clearing the layer's pass window
    /// tables and releasing converted records from the previous pass set.
    fn advance_open_set(&mut self, index: usize, target_set: usize, core: &mut Core, shared: &Shared) {
        if target_set <= self.tiers[index].open_set {
            return;
        }
        let converted = core.take_converted();
        for listed in converted {
            listed.release(&mut self.conveyor);
        }
        self.settle_landings(core);
        let layer = self.tiers[index].layer;
        if core.extents.tier_copy_dma {
            let open_start = self.tiers[index].sets[self.tiers[index].open_set].range.start;
            assert!(
                !self.ring.has_live_set(layer, open_start),
                "layer {layer} open_set {open_start} WindowTable cleared while its generation is still live"
            );
        }
        core.layers[layer].clear_windows();
        self.tiers[index].open_set = target_set;
        self.convey(core, shared);
    }

    /// Ingest `place`'s `flags` at `sequence` into tier `index`'s `set_idx`.
    fn ingest_place(&mut self, index: usize, set_idx: usize, place: usize, sequence: Step, flags: &[u32], core: &Core) {
        let layer = self.tiers[index].layer;
        let experts = core.layers[layer].experts;
        let routed = (0..experts).filter(|&expert| flags[expert] > 0).collect::<Vec<_>>();
        let (mut hits, mut cold) = (Vec::new(), Vec::new());
        let lease = Lease {
            lender: self.conveyor.lending().group,
            records: self.lease_records.as_deref(),
        };
        let tier = &mut self.tiers[index];
        for &expert in &routed {
            if !matches!(tier.sets[set_idx].experts[expert], SetSlot::Unrouted) {
                continue;
            }
            match hit(core, layer, expert, sequence, lease) {
                Some(record) => {
                    tier.sets[set_idx].experts[expert] = SetSlot::Hit;
                    hits.push((expert, record));
                }
                None => {
                    tier.sets[set_idx].assign(expert, sequence, false);
                    cold.push(expert);
                }
            }
        }
        tier.places[place] = Some(Request {
            sequence,
            routed,
            hits,
            cold,
        });
    }

    /// Reset any deferred `WindowTable`s whose layer's last GPU generation has
    /// now retired (never resetting a layer that still has a live or
    /// quarantined generation).
    fn flush_pending_window_resets(&mut self, core: &Core) {
        if self.pending_window_resets.is_empty() {
            return;
        }
        let ready: Vec<usize> = self
            .pending_window_resets
            .iter()
            .copied()
            .filter(|&layer| !self.ring.has_live_layer(layer))
            .collect();
        for layer in ready {
            self.pending_window_resets.remove(&layer);
            core.layers[layer].reset_windows();
        }
    }

    /// Apply FIFO prefill `Pass` GPU reader lifecycle events from
    /// `ExpertTransport`, retiring a generation's `ScratchRing` slots and
    /// deferred `WindowTable` reset ONLY once its producer, copy batches, and
    /// last registered GPU reader have all retired cleanly.
    pub(super) fn release_passes(&mut self, events: &[PassReaderEvent], core: &Core) -> bool {
        let mut released = false;
        for &event in events {
            released |= self.ring.apply_reader_event(event);
        }
        if released {
            self.flush_pending_window_resets(core);
        }
        released
    }

    /// Settle in-flight `PrefillFill` DMA batches on `Copies` across all live
    /// non-quarantined generations. Unholds `HostRecord` source pins ONLY on
    /// definite device completion (`Ok(true)`); on any queue/copy fault
    /// (`Err`), quarantines the generation so uncertain GPU storage and source
    /// pins are never prematurely freed.
    pub(super) fn settle_prefill_copies(&mut self, core: &mut Core, shared: &Shared) -> bool {
        let mut progressed = false;

        // 1. Settle completed non-spinning GPU `routed_round` batches on
        //    `NativeQueue::Fill`: release raw `Conveyor` records ONLY after
        //    `completion.wait()` returns `Ok(())`, and optionally enqueue
        //    async D2H `ScratchRing -> HostTier` warming on `LINK_D2H`
        //    (0.00 s CPU repacking, keeps `HostTier` warm for Request 2).
        if !self.in_flight_gpu_converts.is_empty() {
            let mut still_running = Vec::new();
            for convert in std::mem::take(&mut self.in_flight_gpu_converts) {
                if !convert.completion.is_complete() {
                    still_running.push(convert);
                    continue;
                }
                progressed = true;
                match convert.completion.wait() {
                    Ok(()) => {
                        for &(expert, _, _) in &convert.experts {
                            self.conveyor.release(convert.layer, expert);
                        }
                        if self.ring.accepts_settlement_credit(convert.generation) {
                            let completed = convert.experts.len() as u64;
                            let completed_bytes = completed.saturating_mul(core.layers[convert.layer].expert_bytes());
                            shared
                                .landings
                                .device
                                .fetch_add(completed, std::sync::atomic::Ordering::Relaxed);
                            shared
                                .landings
                                .device_bytes
                                .fetch_add(completed_bytes, std::sync::atomic::Ordering::Relaxed);
                            self.enqueue_d2h_warming(convert.generation, convert.layer, &convert.experts, core, shared);
                        }
                        self.ring.finish_gpu_convert(convert.generation);
                    }
                    Err(error) => {
                        // Uncertain GPU state: quarantine generation and do NOT
                        // release raw conveyor records prematurely.
                        self.ring.quarantine(convert.generation);
                        shared.end_serving(format!("a gpu prefill conversion: {error}"));
                    }
                }
            }
            self.in_flight_gpu_converts = still_running;
        }

        // 2. Settle in-flight `Copies` batches (`PrefillFill` H2D/seed D2D and
        //    `WriteBack` D2H warming).
        if let Some(copier) = &self.copier {
            if !self.in_flight_d2h_warms.is_empty() {
                let mut remaining_warms = Vec::new();
                for warm in std::mem::take(&mut self.in_flight_d2h_warms) {
                    let warm_stack = core.stack(warm.layer);
                    match copier.copies.completed(warm.ticket) {
                        Ok(false) => remaining_warms.push(warm),
                        Ok(true) => {
                            progressed = true;
                            let ok = self.ring.is_live(warm.generation);
                            for (expert, grant, read) in warm.experts {
                                let tier_rec = HostRecord(grant.record());
                                if ok {
                                    grant.map();
                                    core.directory.landed_prompt(warm_stack, tier_rec, expert, read);
                                } else {
                                    core.directory.unlanded(warm_stack, tier_rec);
                                }
                            }
                        }
                        Err(error) => {
                            tracing::warn!(layer = warm.layer, %error, "prefill D2H warming copy failed; ending serving");
                            progressed = true;
                            for (_, grant, _) in warm.experts {
                                core.directory.unlanded(warm_stack, HostRecord(grant.record()));
                            }
                            shared.end_serving(format!("a prefill D2H warming copy: {error}"));
                        }
                    }
                }
                self.in_flight_d2h_warms = remaining_warms;
            }
            let (released_records, first_error, copy_progressed) =
                self.ring.settle_copies(|ticket| copier.copies.completed(ticket));
            progressed |= copy_progressed;
            for (layer, record) in released_records {
                core.directory.unhold_tier(core.stack(layer), record);
            }
            if let Some(error) = first_error {
                shared.end_serving(format!("a prefill scratch fill copy: {error}"));
            }
        }

        if progressed {
            self.flush_pending_window_resets(core);
        }
        progressed
    }

    /// Asynchronously warm `HostTier` on the idle full-duplex PCIe `LINK_D2H`
    /// engine from already-GPU-converted `ScratchRing` slots (zero CPU
    /// repacking). Each claimed `HostTier` slot remains `Landing` (non-readable)
    /// until the D2H ticket completes, and the ticket pins `generation` so
    /// `ScratchRing` slots cannot be reused until BOTH `Pass(L)` and D2H finish.
    fn enqueue_d2h_warming(
        &mut self,
        generation: ScratchGenId,
        layer: usize,
        experts: &[(usize, usize, Option<Step>)],
        core: &mut Core,
        shared: &Shared,
    ) {
        let Some(copier) = &self.copier else {
            return;
        };
        let Some(scratch_tensors) = core.layers[layer].scratch_tensors.as_ref() else {
            return;
        };
        let group = core.layers[layer].group;
        let Some(tier_tensors) = core.groups[group].tier.as_ref() else {
            return;
        };
        let stack = core.stack(layer);
        let mut items: Vec<BatchItem> = Vec::new();
        let mut claimed: Vec<(usize, crate::experts::host_records::Grant, Option<Step>)> = Vec::new();
        for &(expert, ring_slot, read) in experts {
            let grant = match core.directory.claim_conveyed(stack, expert, read) {
                Claim::Taken(grant) => grant,
                Claim::Kept(_) | Claim::Landing | Claim::Short => continue,
            };
            let tier_rec = HostRecord(grant.record());
            for (t_idx, (scratch_tensor, tier_tensor)) in scratch_tensors.iter().zip(tier_tensors.iter()).enumerate() {
                let src = scratch_tensor
                    .slice_leading(ring_slot as u64, ring_slot as u64 + 1)
                    .unwrap_or_else(|error| panic!("layer {layer} tensor {t_idx} d2h warm scratch slice {ring_slot}: {error}"));
                let dst = tier_tensor.records.tensor(u64::from(tier_rec.0)).clone();
                let bytes = src.byte_len();
                items.push(BatchItem::Run(Run {
                    source: src,
                    source_offset: 0,
                    destination: dst,
                    destination_offset: 0,
                    bytes,
                }));
            }
            claimed.push((expert, grant, read));
        }
        if claimed.is_empty() {
            return;
        }
        match copier.copies.post_prefill_write_back(items) {
            Ok(ticket) => {
                self.ring.record_copy_batch(generation, ticket, Vec::new());
                self.in_flight_d2h_warms.push(InFlightD2hWarm {
                    ticket,
                    generation,
                    layer,
                    experts: claimed,
                });
            }
            Err(error) => {
                tracing::warn!(layer, %error, "failed to post prefill D2H warming copy; ending serving");
                let stack = core.stack(layer);
                for (_, grant, _) in claimed {
                    core.directory.unlanded(stack, HostRecord(grant.record()));
                }
                shared.end_serving(format!("a prefill D2H warming copy: {error}"));
            }
        }
    }

    /// Whether an async-DMA (`tier_copy_dma`) scratch request at `(layer,
    /// group, place)` can begin serving now without inverting layer order on
    /// `ScratchRing` or overwriting an earlier pass set's `WindowTable`.
    ///
    /// A later layer must never claim `ScratchRing` slots while any earlier
    /// layer in `self.tiers` still has unserved windows: the earlier layer's
    /// remaining pass sets must run on the GPU first, so letting a later layer
    /// occupy `ScratchRing` (especially with a different mixed-quant
    /// `scratch_form` or partial capacity) would deadlock the earlier layer
    /// waiting for `ScratchRing` while the later layer waits for the earlier
    /// layer on the GPU.
    pub(super) fn can_arrive_async(&self, layer: usize, group: Step, place: usize) -> bool {
        if self
            .tiers
            .iter()
            .any(|earlier| (earlier.group, earlier.layer) < (group, layer) && !earlier.all_served())
        {
            return false;
        }
        let Some(tier) = self.tiers.iter().find(|tier| (tier.group, tier.layer) == (group, layer)) else {
            return true;
        };
        let target_set = tier.set_of(place);
        if target_set <= tier.open_set {
            return true;
        }
        let open_start = tier.sets[tier.open_set].range.start;
        !self.ring.has_live_set(layer, open_start)
    }

    /// The device is at `progress`: forget the tiers of the layers the
    /// served group is past (their backs read no record any more), reset
    /// their pass window tables for resident passes (deferring the reset on
    /// `tier_copy_dma` until the layer's last GPU generation retires so an
    /// in-flight `Pass(L)` never reads a reset `WindowTable` or overwritten
    /// `ScratchRing` slot), free the conveyor's records of those layers, and
    /// once it is past the group, clear the conveyor as soon as nothing of the
    /// group runs ([`Self::clear_past`]).
    /// Where the group's backs lie in the device's order is read from the
    /// steps now: a group cut in before one of its layers moves them later.
    pub(super) fn advance(&mut self, progress: Point, core: &mut Core, shared: &Shared) {
        let Some(serving) = self.conveyor.serving.as_mut() else {
            return;
        };
        let steps = &core.steps;
        if progress >= steps.after(serving.group.first()) {
            serving.past = true;
        }
        let serving = *serving;
        for tier in &self.tiers {
            if progress > steps.point(tier.group, tier.layer, serving.group.last()) {
                if core.extents.tier_copy_dma && self.ring.has_live_layer(tier.layer) {
                    // Host-side arrival of layer L+1 does NOT prove Pass(L) has
                    // retired on GPU: defer WindowTable reset until Pass(L)'s
                    // generation-specific GPU last-reader fence retires, and
                    // NEVER release ScratchRing slots wholesale here.
                    self.pending_window_resets.insert(tier.layer);
                } else {
                    self.pending_window_resets.remove(&tier.layer);
                    core.layers[tier.layer].reset_windows();
                }
            }
        }
        // Fold any retiring tier's cold-tail routing observation before drop.
        for tier in &mut self.tiers {
            if progress > steps.point(tier.group, tier.layer, serving.group.last()) && !tier.tail_recorded {
                let (routed_cold, total_cold) =
                    count_initial_cold_routed(&tier.initial_cold, &tier.group_routes);
                self.tail_routed_cold += routed_cold;
                self.tail_total_cold += total_cold;
                tier.tail_recorded = true;
            }
        }
        // A tier the device is past holds nothing: its slots are the
        // scratch's, which the group returns as it clears.
        self.tiers.retain(|tier| progress <= steps.point(tier.group, tier.layer, serving.group.last()));
        if !serving.past {
            // A layer every step of the group is past lists none of the
            // records carrying its experts.
            let is_past = |layer: usize| progress > steps.point(serving.group.first(), layer, serving.group.last());
            self.conveyor.release_past(is_past);
            let before = self.proactive_live.len();
            self.proactive_live.retain(|&(layer, _)| !is_past(layer));
            self.proactive_unused += (before - self.proactive_live.len()) as u64;
            return;
        }
        self.clear_past(core, shared);
    }

    /// The group served is past: once no read, landing, copy batch, or GPU
    /// pass reader of it runs, empty the conveyor, release the tier records
    /// its rounds held, reset non-quarantined window tables, and return the
    /// lender's records empty (never clearing if any generation is quarantined
    /// due to uncertain device state). Until then nothing is done, and the next
    /// group's requests wait ([`Self::clearing`]). Whether it cleared.
    pub(super) fn clear_past(&mut self, core: &mut Core, shared: &Shared) -> bool {
        let Some(serving) = self.conveyor.serving.filter(|serving| serving.past) else {
            return false;
        };
        // Cancel any in-flight background CPU repacks from conveyor records so
        // the next prompt group never stalls behind previous-group landings.
        self.conveyor.cancel_landings();
        // Its landings from the conveyor end before a record takes another
        // read, each learned before a decode request asks the tier for its
        // expert.
        self.settle_landings(core);
        if !self.conveyor.quiet() {
            return false;
        }
        // The group has ended on the device, so no new GPU pass for it can be
        // admitted; close any remaining open producer/reader admission on its
        // generations while still waiting for already-registered GPU readers
        // and in-flight `Copies` batches to retire cleanly.
        self.ring.close_group_admission(serving.group.first());
        // Route copy settlement through the single error-reporting owner so a
        // first copy fault is never discarded and always ends serving.
        self.settle_prefill_copies(core, shared);
        // Never clear past any unretired generation (including quarantined
        // ones) or in-flight GPU conversion / D2H warming batch: doing so would
        // return lent scratch/conveyor storage or admit another prompt group
        // whose `publish` asserts `!has_live_layer`.
        if self.ring.has_unretired()
            || !self.in_flight_gpu_converts.is_empty()
            || !self.in_flight_d2h_warms.is_empty()
        {
            return false;
        }
        self.flush_pending_window_resets(core);
        for tier in self.tiers.drain(..) {
            if !self.ring.has_live_layer(tier.layer) {
                self.pending_window_resets.remove(&tier.layer);
                core.layers[tier.layer].reset_windows();
            }
        }
        self.conveyor.clear();
        // The device is past every tier copy of the group.
        for (layer, record) in self.held.drain(..) {
            core.directory.unhold_tier(core.stack(layer), record);
        }
        debug_assert!(!self.ring.has_quarantined(), "has_unretired() blocks quarantined generations");
        core.directory.end_prompt_group(self.conveyor.lending().group);
        self.conveyor.serving = None;
        self.lease_records = None;
        self.extended_lease_records.clear();
        self.compact_scratch = false;
        self.pillar_c_attempted = None;
        self.proactive_unused += self.proactive_live.len() as u64;
        self.proactive_live.clear();
        self.proactive_evicted_keys.clear();
        self.tail_routed_cold = 0;
        self.tail_total_cold = 0;
        let now = Instant::now();
        if let Some(since) = self.blocked_demand_since.take() {
            self.blocked_demand_ms += now.saturating_duration_since(since).as_secs_f64() * 1e3;
        }
        if let Some(since) = self.underfed_ssd_since.take() {
            self.underfed_ssd_ms += now.saturating_duration_since(since).as_secs_f64() * 1e3;
        }
        if self.conveyor_peak_reading > 0 || self.conveyor_no_free_stalls > 0 {
            let stream_due_mib = core.table.source().stream_due() as f64 / (1024.0 * 1024.0);
            tracing::info!(
                group = serving.group.first(),
                records = self.conveyor.records(),
                stream_due_mib = format_args!("{stream_due_mib:.1}"),
                peak_reading = self.conveyor_peak_reading,
                peak_held = self.conveyor_peak_held,
                peak_listed = self.conveyor_peak_listed,
                min_free = if self.conveyor_min_free == usize::MAX { 0 } else { self.conveyor_min_free },
                no_free_stalls = self.conveyor_no_free_stalls,
                blocked_demand_ms = format_args!("{:.1}", self.blocked_demand_ms),
                underfed_ssd_ms = format_args!("{:.1}", self.underfed_ssd_ms),
                "prefill conveyor occupancy"
            );
        }
        self.conveyor_peak_reading = 0;
        self.conveyor_peak_held = 0;
        self.conveyor_peak_listed = 0;
        self.conveyor_min_free = usize::MAX;
        self.conveyor_no_free_stalls = 0;
        self.blocked_demand_ms = 0.0;
        self.underfed_ssd_ms = 0.0;
        true
    }

    /// `mark` came at `at` at `layer` of the group the conveyor serves
    /// (`Telemetry::mark`).
    fn mark_at(&self, shared: &Shared, layer: usize, mark: Mark, at: Instant) {
        let serving = self.conveyor.serving.expect("a group's event comes while the conveyor serves it");
        shared.telemetry.mark(serving.group.first(), serving.group.last(), layer, mark, at);
    }

    /// `mark` came now at `layer` of the group the conveyor serves.
    fn mark(&self, shared: &Shared, layer: usize, mark: Mark) {
        self.mark_at(shared, layer, mark, Instant::now());
    }

    /// Serve group `group`'s scratch requests from the conveyor, from its
    /// first: the group is scratch-served, as the steps that began it read it
    /// (`Steps::scratch_group`; any other is an invariant violation); its
    /// lease of the lender's records is granted as they free
    /// ([`Self::lease`]), before any hit is taken, and returns once the
    /// device is past the group.
    fn serve_group(&mut self, group: Step, shared: &Shared) {
        match self.conveyor.serving {
            Some(serving) if serving.group.first() == group => return,
            Some(serving) => panic!("the conveyor serves group {} past it", serving.group.first()),
            None => {}
        }
        let scratch_group = shared.steps.scratch_group(group).unwrap_or_else(|| panic!("the conveyor serves group {group}, which is not scratch-served"));
        assert_eq!(scratch_group.first(), group, "the conveyor serves group {group} from its first step");
        self.conveyor.serving = Some(Serving { group: scratch_group, past: false });
        self.lease_records = None;
        self.extended_lease_records.clear();
        self.compact_scratch = false;
        self.pillar_c_attempted = None;
        self.proactive_unused += self.proactive_live.len() as u64;
        self.proactive_live.clear();
        self.proactive_evicted_keys.clear();
        self.tail_routed_cold = 0;
        self.tail_total_cold = 0;
    }

    /// Take the request `at` its point from chain place `place`, as its
    /// step's front published it, the device past its own step's back at
    /// the layer before: of the experts it is the group's first to route
    /// there, pin the bank's hits, read in place, and read the rest into their
    /// conveyor records, as demand reads behind those taken before it
    /// (`Scratch::convey`).
    pub(super) fn publish(&mut self, at: At, place: usize, core: &mut Core, shared: &Shared) {
        let Point { group, layer, sequence, .. } = at.point;
        let experts = core.layers[layer].experts;
        self.published[layer] = sequence;
        self.serve_group(group, shared);
        self.mark(shared, layer, Mark::Requested(sequence));
        // The lease is granted before any hit is taken, so no tier pins a
        // lent record.
        self.lease(core, shared);
        let index = match self.tiers.iter().position(|tier| (tier.group, tier.layer) == (group, layer)) {
            Some(index) => index,
            None => {
                let steps = self.conveyor.serving.expect("the conveyor serves the group").group.steps();
                let sets: Vec<PassSet> = if core.extents.windows > 1 {
                    let merged = shared.steps.merges_of(group, layer);
                    crate::programs::native_target_graph::Passes::with_launches(core.extents.pass_launches)
                        .sets(steps as usize, merged)
                        .map(|range| PassSet::new(range, experts))
                        .collect()
                } else if steps > 0 {
                    vec![PassSet::new(0..steps as usize, experts)]
                } else {
                    Vec::new()
                };
                let first_place = shared.steps.first_place_of(group, layer).min(steps as usize);
                let cursor = sets.iter().enumerate().find_map(|(set_idx, set)| {
                    let start = first_place.max(set.range.start);
                    (start < set.range.end).then_some((set_idx, 0, start))
                });
                let open_set = cursor.map_or(0, |(set_idx, _, _)| set_idx);
                self.pending_window_resets.remove(&layer);
                assert!(
                    !self.ring.has_live_layer(layer),
                    "layer {layer} WindowTable cleared for group {group} while a prior generation is still live"
                );
                core.layers[layer].clear_windows();
                let stack = core.stack(layer);
                let initial_cold: Vec<bool> = (0..experts)
                    .map(|e| {
                        core.directory.held(stack, e).is_none()
                            && core.directory.tier_record(stack, e).is_none()
                    })
                    .collect();
                self.tiers.push(Tier {
                    group,
                    layer,
                    layer_window: core.layers[layer].layer_window,
                    windows: core.extents.windows,
                    sets,
                    group_routes: vec![None; experts],
                    open_set,
                    cursor,
                    taken: first_place,
                    served_windows: first_place * core.extents.windows as usize,
                    places: vec![None; self.flags.len()],
                    seeds: None,
                    initial_cold,
                    tail_recorded: false,
                });
                self.tiers.len() - 1
            }
        };
        let flags = (0..experts)
            .map(|expert| u32::try_from(self.flags[place].load(expert)).expect("a routed count"))
            .collect::<Vec<_>>();
        {
            let total_flags: u64 = flags.iter().map(|&flag| u64::from(flag)).sum();
            let chunk_tokens = if core.extents.selected > 0 {
                total_flags as f64 / core.extents.selected as f64
            } else {
                0.0
            };
            let tier = &mut self.tiers[index];
            let stack = core.stack(layer);
            if tier.taken > 0 && chunk_tokens > 0.0 {
                let decay = pe128_decay(chunk_tokens);
                tier.decay_routes(decay);
                core.directory.decay_prompt_layer(stack, decay);
            }
            for (expert, &flag) in flags.iter().enumerate() {
                if flag > 0 {
                    tier.record_route(expert, flag, sequence);
                    // The group routes these experts at this step, which the
                    // ranking logs once the group ends: until then every
                    // taking ranks each beside this read, a use at this step,
                    // so the landings and seeds rank the layer's experts by
                    // the prompt's `pe128` recency-weighted use as its pass
                    // resolves, never by index.
                    core.directory.read_pending_count(stack, expert, sequence, flag);
                }
            }
            tier.taken += 1;
        }
        let set_idx = self.tiers[index].set_of(place);
        self.ingest_place(index, set_idx, place, sequence, &flags, core);
        let group_steps = self
            .conveyor
            .serving
            .expect("the conveyor serves the group")
            .group
            .steps() as usize;
        if self.tiers[index].taken >= group_steps && !self.tiers[index].tail_recorded {
            let tier = &mut self.tiers[index];
            let (routed_cold, total_cold) =
                count_initial_cold_routed(&tier.initial_cold, &tier.group_routes);
            self.tail_routed_cold += routed_cold;
            self.tail_total_cold += total_cold;
            tier.tail_recorded = true;
        }
        self.convey(core, shared);
    }

    /// Carry every tier's cold experts as far as records allow, in the
    /// device's order (the `Conveyor`'s rule): by tier, then by the step
    /// that reads each expert, then by the round that lists it
    /// (`Tier::order`). Free the records of the rounds the device has
    /// converted (`Core::take_converted`); settle the reads that ended,
    /// landing each into the host tier beside a discrete device
    /// (`Self::land_conveyed`); and read each
    /// deferred expert into a free conveyor record of its form whose lent
    /// records it may claim. An expert takes a record only while those free exceed
    /// what the experts before it in that order still lack, so no record
    /// goes to an expert the device needs after one still waiting for it;
    /// and the earliest expert waiting, none free, takes the record of the
    /// latest expert after it that holds one unlisted (held whole), which is
    /// read again. So the expert the device waits on always progresses. A
    /// read that fails, or an engine that takes no job, fails the step that
    /// reads the expert,
    /// with why, and stays its tier's (`ColdRead::Failed`) until a later step
    /// takes it over. Deferred experts the host tier keeps whole take no
    /// record: the fill copies them from the tier in place. Whether a read
    /// or landing it settled had ended, or a round's records freed as the
    /// device converted them: completed progress.
    /// Whether conveyor record `record` of `layer`'s form has all of its
    /// underlying lent records claimed by the group's lease.
    fn admits_conveyor(conveyor: &Conveyor, core: &Core, layer: usize, record: u32) -> bool {
        let lending = conveyor.lending();
        core.layers[layer].stored.iter().flat_map(|stored| lending.records(stored.pool, record)).all(|lent| {
            core.directory.lent_claimed(lending.group, HostRecord(u32::try_from(lent).expect("lent records fit u32")))
        })
    }

    /// Submit a coalesced batch of conveyor reads for `layer`: one
    /// `Reader::request` so `seismic_io::pieces` merges contiguous
    /// `gate`/`up`/`down` slices across experts into bulk sequential reads.
    fn submit_conveyor_batch(
        &mut self,
        core: &Core,
        shared: &Shared,
        index: usize,
        layer: usize,
        batch: &mut Vec<(usize, usize, u32)>,
        batch_reads: &mut Vec<Read>,
    ) {
        if batch.is_empty() {
            return;
        }
        let reads = std::mem::take(batch_reads);
        // A stream's read: the group's rounds consume its conveyor
        // at the link's rate, so it holds back no read ahead (a
        // hint's) beside it.
        match core.table.source().request(reads, Want::streamed()) {
            Ok(ticket) => {
                let ticket = Arc::new(ticket);
                // Its end is an event: a round may await it.
                let events = shared.events().clone();
                ticket.on_end(move |_, _| events.notify());
                for (set_idx, expert, record) in batch.drain(..) {
                    if self.proactive_evicted_keys.remove(&(layer, expert)) {
                        self.proactive_evicted_reread += 1;
                        self.proactive_evicted_reread_bytes += core.layers[layer].expert_bytes();
                    }
                    self.conveyor.reading(layer, expert, ticket.clone(), record);
                    self.tiers[index].sets[set_idx].mark_active(layer, expert);
                    self.mark(shared, layer, Mark::Submitted);
                }
            }
            Err(reason) => {
                for (set_idx, expert, record) in batch.drain(..) {
                    self.conveyor.untake(record);
                    self.tiers[index].sets[set_idx].fail_read(expert, reason.clone(), shared);
                }
            }
        }
    }

    pub(super) fn convey(&mut self, core: &mut Core, shared: &Shared) -> bool {
        // A group past carries nothing more: what of it runs ends, and the
        // conveyor clears (`Self::clear_past`).
        if !self.conveyor.serving.is_some_and(|serving| !serving.past) {
            return false;
        }
        // The records of the rounds the device has converted free first.
        let converted = core.take_converted();
        let freed = !converted.is_empty();
        for listed in converted {
            listed.release(&mut self.conveyor);
        }
        let settled = self.conveyor.settle();
        for &(layer, ..) in &settled.landed {
            self.mark(shared, layer, Mark::Landed);
        }
        let landed = self.settle_landings(core);
        let mut ended = freed || settled.ended + landed > 0;
        self.land_conveyed(core, shared, settled.landed);
        // Each failed expert stays its tier's, failing the step that reads
        // it: at once, if its round is being served, else at its round 0.
        for (layer, expert, reason) in settled.failed {
            if let Some(tier) = self.tiers.iter_mut().find(|tier| tier.layer == layer) {
                tier.fail_read(expert, reason, shared);
            }
        }
        ended |= self.lease(core, shared);
        let knee = core.table.source().knee();
        for index in 0..self.tiers.len() {
            let layer = self.tiers[index].layer;
            // What the earlier tiers still lack: their experts not yet read, a
            // conveyor record each (all staging pools share one conveyor).
            let lack_read = self.tiers[..index]
                .iter()
                .map(|tier| tier.deferred_experts().filter(|&(set_idx, expert)| !self.waits(core, tier, set_idx, expert)).count())
                .sum::<usize>();
            let free_conveyor = |conveyor: &Conveyor, core: &Core| {
                conveyor.free_conveyor(layer, |record| Self::admits_conveyor(conveyor, core, layer, record))
            };
            // Those the host tier keeps whole, or lands, take no record.
            let mut deferred = self.tiers[index]
                .deferred_experts()
                .filter(|&(set_idx, expert)| !self.waits(core, &self.tiers[index], set_idx, expert))
                .collect::<Vec<_>>();
            let tier = &self.tiers[index];
            deferred.sort_by_key(|&(set_idx, expert)| tier.order(set_idx, expert));
            let expert_bytes = core.layers[layer].expert_bytes();
            let max_unscheduled = (16 * 1024 * 1024 / expert_bytes.max(1)).clamp(2, 8) as usize;
            let mut batch: Vec<(usize, usize, u32)> = Vec::new();
            let mut batch_order: Option<(usize, bool, usize, Option<Step>, Option<u32>)> = None;
            let mut batch_reads: Vec<Read> = Vec::new();
            for (set_idx, expert) in deferred {
                let order = self.tiers[index].order(set_idx, expert);
                let round = order.4;
                let same_batch = batch_order == Some(order)
                    && (round.is_some()
                        || (batch.len() < max_unscheduled
                            && batch.last().is_some_and(|&(_, prev, _)| expert == prev + 1)));
                if !batch.is_empty() && !same_batch {
                    self.submit_conveyor_batch(core, shared, index, layer, &mut batch, &mut batch_reads);
                    batch_order = None;
                }
                if self.conveyor.state(layer, expert).is_some() {
                    // An earlier pass set still owns this conveyor entry; wait
                    // for its round to release it before reading for `set_idx`.
                    let owned_by_earlier_set = self.tiers[index].sets[..set_idx]
                        .iter()
                        .any(|earlier| earlier.experts[expert].is_cold());
                    if owned_by_earlier_set {
                        continue;
                    }
                    // Orphaned in the conveyor (e.g. forfeited by an earlier set
                    // or prefetched proactively for `L+1`): adopt it.
                    if self.proactive_live.remove(&(layer, expert)) {
                        self.proactive_adopted += 1;
                    }
                    self.tiers[index].sets[set_idx].mark_active(layer, expert);
                    continue;
                }
                // A scratch slot no step uses before the expert's round
                // converts it carries it first, at no conveyor record, while
                // the drive lacks work, its reads in flight short of its
                // link's knee: past that a read only queues, ahead of
                // whatever the device turns out to need sooner.
                let in_flight = self.conveyor.reads_in_flight() + batch.len();
                let short_of_work = in_flight as u64 * expert_bytes < knee;
                let lent = if short_of_work { self.lendable_slot(core, index, set_idx, expert) } else { None };
                let record = match lent {
                    Some(slot) => self.conveyor.slot_record(slot),
                    None => {
                        let mut records = free_conveyor(&self.conveyor, core);
                        while records.is_empty() && lack_read == 0 {
                            // First reclaim any unowned proactive lookahead
                            // `State::Held` record compatible with `layer`
                            // before touching active-tier records.
                            let conveyor = &mut self.conveyor;
                            let tiers = &self.tiers;
                            let evicted = {
                                // Snapshot which records are admitted for `layer`.
                                let total = conveyor.records() as u32;
                                let admitted: Vec<bool> = (0..total)
                                    .map(|r| Self::admits_conveyor(conveyor, core, layer, r))
                                    .collect();
                                conveyor.evict_unowned_held_for(
                                    layer,
                                    |r| admitted.get(r as usize).copied().unwrap_or(false),
                                    |l, e| {
                                        tiers.iter().any(|t| {
                                            t.layer == l && t.sets.iter().any(|s| s.experts[e].is_cold())
                                        })
                                    },
                                )
                            };
                            if let Some((ev_layer, ev_expert)) = evicted {
                                if self.proactive_live.remove(&(ev_layer, ev_expert)) {
                                    self.proactive_evicted += 1;
                                    self.proactive_evicted_keys.insert((ev_layer, ev_expert));
                                }
                                records = free_conveyor(&self.conveyor, core);
                                continue;
                            }
                            let holds = |state: &State| {
                                matches!(*state, State::Held { record }
                                    if self.conveyor.slot_of(record).is_none()
                                        && Self::admits_conveyor(&self.conveyor, core, layer, record))
                            };
                            let Some((at, other)) = self.latest_after(index, set_idx, expert, holds) else {
                                break;
                            };
                            self.yield_record(at, other);
                            records = free_conveyor(&self.conveyor, core);
                        }
                        if records.is_empty() {
                            if let Some(record) = self.conveyor.landing_only_record(layer, |record| Self::admits_conveyor(&self.conveyor, core, layer, record)) {
                                self.conveyor.cancel_landing_for(layer, record);
                            }
                        }
                        let Some(&record) = records.get(lack_read) else {
                            self.conveyor_no_free_stalls += 1;
                            break;
                        };
                        record
                    }
                };
                self.conveyor.take(layer, expert, record);
                batch_reads.extend(core.reads_to(layer, expert, &self.conveyor, record));
                batch.push((set_idx, expert, record));
                batch_order = Some(order);
            }
            self.submit_conveyor_batch(core, shared, index, layer, &mut batch, &mut batch_reads);
        }
        // Track conveyor occupancy and real blocked-demand / underfed-SSD intervals.
        {
            let (reading, held, listed) = self.conveyor.state_counts();
            self.conveyor_peak_reading = self.conveyor_peak_reading.max(reading);
            self.conveyor_peak_held = self.conveyor_peak_held.max(held);
            self.conveyor_peak_listed = self.conveyor_peak_listed.max(listed);
            let free = self.conveyor.records().saturating_sub(reading + held + listed);
            self.conveyor_min_free = self.conveyor_min_free.min(free);
            let now = Instant::now();
            let ready_demand = self.tiers.iter().any(|tier| {
                tier.deferred_experts()
                    .any(|(set_idx, expert)| !self.waits(core, tier, set_idx, expert))
            });
            let blocked_on_records = ready_demand && free == 0;
            if blocked_on_records {
                self.blocked_demand_since.get_or_insert(now);
            } else if let Some(since) = self.blocked_demand_since.take() {
                self.blocked_demand_ms += now.saturating_duration_since(since).as_secs_f64() * 1e3;
            }
            let expert_bytes = self
                .tiers
                .first()
                .map_or(0, |t| core.layers[t.layer].expert_bytes());
            let outstanding_bytes = (reading as u64).saturating_mul(expert_bytes);
            let underfed = blocked_on_records && outstanding_bytes < core.table.source().stream_due();
            if underfed {
                self.underfed_ssd_since.get_or_insert(now);
            } else if let Some(since) = self.underfed_ssd_since.take() {
                self.underfed_ssd_ms += now.saturating_duration_since(since).as_secs_f64() * 1e3;
            }
        }
        // Proactive cross-layer prefill conveyor (both UMA `Placer::Bank` and
        // discrete `Placer::Tier`): once all published tiers have submitted
        // their own deferred NVMe reads (`total_lack == 0`), fill remaining
        // free conveyor records with contiguous batched reads for upcoming
        // layers `L+1..=L+2` whenever `prefill_hit_probability(E, K, M)` clears
        // the drive's cost-model `ReadAdmission::break_even`. Active demand
        // always has strict priority (`total_lack == 0` gate + `evict_unowned_held`),
        // and `convey()` seamlessly adopts already-`Held` / `Reading` entries
        // when `publish(L+1)` arrives (zero duplicate SSD reads).
        let total_lack: usize = self
            .tiers
            .iter()
            .map(|tier| {
                tier.deferred_experts()
                    .filter(|&(set_idx, expert)| !self.waits(core, tier, set_idx, expert))
                    .count()
            })
            .sum();
        if total_lack == 0 {
            let group_steps = self
                .conveyor
                .serving
                .expect("conveyor serves group")
                .group
                .steps() as usize;
            // Only issue proactive `L+1` reads once ALL places of `last_tier`
            // have published (`taken >= group_steps`): unpublished places of
            // Layer `L` itself will otherwise immediately need compatible
            // conveyor records and evict premature `L+1` reads.
            if let Some(last_tier) = self.tiers.last().filter(|tier| tier.taken >= group_steps) {
                let total_choices: u64 = last_tier
                    .group_routes
                    .iter()
                    .filter_map(|r| r.map(|route| u64::from(route.count)))
                    .sum();
                let selected = core.extents.selected;
                let tokens = if selected > 0 {
                    total_choices as f64 / selected as f64
                } else {
                    0.0
                };
                // Cap proactive lookahead strictly to `L+1` (no `L+2`
                // over-prefetch that can cause avoidable evictions on `L+1`
                // arrival).
                let start_layer = last_tier.layer + 1;
                let end_layer = (start_layer + 1).min(core.layers.len());
                let group_first = self
                    .conveyor
                    .serving
                    .expect("conveyor serves group")
                    .group
                    .first();
                if !matches!(self.pillar_c_attempted, Some((g, _)) if g == group_first) {
                    self.pillar_c_attempted = Some((group_first, BTreeMap::new()));
                }
                let is_tiered = core.extents.tier_copy_dma;
                for next_layer in start_layer..end_layer {
                    if self.tiers.iter().any(|t| t.layer == next_layer) {
                        continue;
                    }
                    let next_experts = core.layers[next_layer].experts;
                    let expert_bytes = core.layers[next_layer].expert_bytes();
                    let max_ahead = ahead_queue_bound(knee, expert_bytes, shared.compute.workers());
                    let admission = prefill_storage_admission(expert_bytes);
                    let uniform_p = prefill_hit_probability(next_experts, selected, tokens);
                    let obs = if self.tail_total_cold > 0 {
                        TailObservation::Observed {
                            routed: self.tail_routed_cold,
                            total: self.tail_total_cold,
                        }
                    } else {
                        TailObservation::Unknown
                    };
                    // Single priced admission owner (`ReadAdmission::break_even`)
                    // gated by explicit `TailObservation` (zero arbitrary 0.5
                    // constants).
                    let Some(hit_prob) = observed_cold_tail_hit_rate(obs, uniform_p) else {
                        break;
                    };
                    if !admits_prefill_prefetch(hit_prob, &admission, expert_bytes, 0.0) {
                        break;
                    }
                    if is_tiered && shared.compute.ahead_queued() >= max_ahead {
                        break;
                    }
                    // Reserve a format-compatible mandatory demand wave
                    // (`round_records`, or two rounds when conveyor holds >= 4
                    // rounds); reservation and batch admission share one owner
                    // (`Conveyor::try_take_proactive_batch`).
                    let conveyor_len = self.conveyor.records();
                    let round = core.extents.round_records;
                    let demand_reserve = if conveyor_len >= 4 * round {
                        2 * round
                    } else {
                        round.min(conveyor_len)
                    };
                    let max_batch = (16 * 1024 * 1024 / expert_bytes.max(1)).clamp(2, 8) as usize;
                    let mut candidates: Vec<usize> = Vec::with_capacity(max_batch);
                    let submit_proactive = |conveyor: &mut Conveyor,
                                            attempted: &mut Option<(Step, BTreeMap<usize, Vec<bool>>)>,
                                            live: &mut HashSet<(usize, usize)>,
                                            issued: &mut u64,
                                            candidates: &mut Vec<usize>|
                     -> bool {
                        if candidates.is_empty() {
                            return true;
                        }
                        let current_layer = last_tier.layer;
                        let Some(taken) = conveyor.try_take_proactive_batch(
                            next_layer,
                            candidates,
                            current_layer,
                            demand_reserve,
                            |c, record| Self::admits_conveyor(c, core, next_layer, record),
                            |c, record| Self::admits_conveyor(c, core, current_layer, record),
                        ) else {
                            candidates.clear();
                            return false;
                        };
                        candidates.clear();
                        let mut reads: Vec<Read> = Vec::new();
                        for &(exp, rec) in &taken {
                            reads.extend(core.reads_to(next_layer, exp, conveyor, rec));
                        }
                        if let Ok(ticket) = core.table.source().request(reads, Want::streamed()) {
                            let events = shared.events().clone();
                            ticket.on_end(move |_, _| events.notify());
                            let ticket = Arc::new(ticket);
                            let bits = attempted
                                .as_mut()
                                .expect("initialized above")
                                .1
                                .entry(next_layer)
                                .or_insert_with(|| vec![false; next_experts]);
                            for &(exp, rec) in &taken {
                                conveyor.reading(next_layer, exp, Arc::clone(&ticket), rec);
                                bits[exp] = true;
                                live.insert((next_layer, exp));
                            }
                            *issued += taken.len() as u64;
                            true
                        } else {
                            // Never mark `attempted` on a refused submission so
                            // neither lookahead nor demand is stranded.
                            for &(_, rec) in &taken {
                                conveyor.untake(rec);
                            }
                            false
                        }
                    };
                    let mut out_of_records = false;
                    let next_stack = core.stack(next_layer);
                    for expert in 0..next_experts {
                        let already_attempted = self
                            .pillar_c_attempted
                            .as_ref()
                            .and_then(|(_, map)| map.get(&next_layer))
                            .is_some_and(|bits| bits.get(expert).copied().unwrap_or(false));
                        if already_attempted {
                            continue;
                        }
                        if is_tiered && shared.compute.ahead_queued() >= max_ahead {
                            out_of_records = true;
                            break;
                        }
                        if core.directory.held(next_stack, expert).is_some()
                            || core.directory.tier_record(next_stack, expert).is_some()
                            || core.directory.lands(next_stack, expert)
                            || core.directory.unread_ahead(next_stack, expert)
                            || self.conveyor.state(next_layer, expert).is_some()
                        {
                            continue;
                        }
                        let contiguous = candidates.last().is_some_and(|&prev| expert == prev + 1);
                        if !candidates.is_empty() && (!contiguous || candidates.len() >= max_batch) {
                            if !submit_proactive(
                                &mut self.conveyor,
                                &mut self.pillar_c_attempted,
                                &mut self.proactive_live,
                                &mut self.proactive_issued,
                                &mut candidates,
                            ) {
                                out_of_records = true;
                                break;
                            }
                        }
                        candidates.push(expert);
                    }
                    if !submit_proactive(
                        &mut self.conveyor,
                        &mut self.pillar_c_attempted,
                        &mut self.proactive_live,
                        &mut self.proactive_issued,
                        &mut candidates,
                    ) || out_of_records
                    {
                        break;
                    }
                }
            }
        }
        ended
    }

    /// The scratch slot that may carry deferred expert `expert` of tier
    /// `index`'s pass set `set_idx` until its round converts it out, if one
    /// may: where the host addresses the scratch, once the group holds it, a
    /// slot no expert carries that nothing writes or reads before that round.
    /// - The layers before this one still served must lay their slots in
    ///   its bytes (one scratch form) and have every step's request taken,
    ///   so their use is known: a slot of one of their cold experts in any
    ///   active or future pass set and window is converted into and read by
    ///   their passes until the device is past their layer.
    /// - Earlier unserved `(s', w') < (set_idx, w)` in this tier must have
    ///   all their places taken so their cold experts are known, and none may
    ///   convert into `slot` (`w' * lw + slot`).
    /// - Within `(set_idx, w)`, this layer converts into `slot` only in
    ///   `slot_expert = w * lw + slot`'s round, where that expert is cold,
    ///   which must follow the borrower's: a later step's does; of the
    ///   borrower's own step, a later round once the rounds are fixed, or,
    ///   before, the round [`compose_rounds`] gives an expert no record
    ///   carries yet, after its slot's borrower. That last is taken only
    ///   where no slot is free outright, for a step of more than one round
    ///   in this window, and by a borrower whose own slot `expert % lw` no
    ///   expert of its step in this window borrows, so composing binds one
    ///   way only.
    /// - A later layer converts only after this layer's pass.
    ///
    /// [`Self::reclaim_slots`] holds a round whose slot's borrower could not
    /// be ordered first.
    fn lendable_slot(&self, core: &Core, index: usize, set_idx: usize, expert: usize) -> Option<usize> {
        if self.compact_scratch {
            return None;
        }
        let tier = &self.tiers[index];
        let lw = tier.layer_window;
        let w = expert / lw;
        let reader = tier.sets[set_idx].experts[expert].reader()?;
        let serving = self.conveyor.serving?;
        if core.layers[tier.layer].slots.is_none() || !self.leased(core) {
            return None;
        }
        let lending = self.conveyor.lending();
        let steps = (serving.group.last() - serving.group.first() + 1) as usize;
        let form = &core.layers[tier.layer].scratch_form;
        let before = || self.tiers.iter().filter(|other| (other.group, other.layer) < (tier.group, tier.layer));
        if before().any(|other| other.taken < steps || core.layers[other.layer].scratch_form != *form) {
            return None;
        }
        // If any earlier unserved `(s', w') < (set_idx, w)` in this tier has
        // places not yet taken, its cold experts are not yet known.
        for s in tier.open_set..=set_idx {
            let has_earlier_window = s < set_idx || w > 0;
            if has_earlier_window && tier.taken < tier.sets[s].range.end {
                return None;
            }
        }
        let read_before = |slot: usize| {
            let earlier_tier = before().any(|other| {
                let olw = other.layer_window;
                other.sets[other.open_set..].iter().any(|set| {
                    (0..other.windows as usize).any(|ow| {
                        set.experts.get(ow * olw + slot).is_some_and(SetSlot::is_cold)
                    })
                })
            });
            if earlier_tier {
                return true;
            }
            (tier.open_set..=set_idx).any(|s| {
                let windows = if s < set_idx { tier.windows as usize } else { w };
                (0..windows).any(|ow| {
                    tier.sets[s].experts.get(ow * lw + slot).is_some_and(SetSlot::is_cold)
                })
            })
        };
        // Whether its rounds in `(set_idx, w)` may still be composed to put
        // its slot's expert after it: they are not yet fixed, they are more
        // than one, and no expert of them borrows its own slot `expert % lw`
        // (so none is both a borrower and a slot's expert, and composing binds
        // only one way).
        let set = &tier.sets[set_idx];
        let composable = set.experts[expert].round().is_none()
            && set
                .experts
                .iter()
                .enumerate()
                .filter(|&(other, other_slot)| other / lw == w && other_slot.reader() == Some(reader))
                .count()
                > core.extents.round_records
            && !self.conveyor.borrower(expert % lw).is_some_and(|(layer, other)| {
                layer == tier.layer && other / lw == w && set.experts[other].reader() == Some(reader)
            });
        // Whether `(set_idx, w)` converts into `slot` only after `expert`'s
        // round: outright, or once its rounds are composed (the slot taken
        // only where none is free outright).
        let after = |slot: usize| {
            let slot_expert = w * lw + slot;
            if slot_expert == expert {
                return None;
            }
            match set.experts.get(slot_expert) {
                None | Some(SetSlot::Unrouted | SetSlot::Hit) => Some(false),
                Some(SetSlot::Cold(cold)) if cold.reader != reader => (cold.reader > reader).then_some(false),
                Some(SetSlot::Cold(cold)) => match cold.stage {
                    ColdStage::Scheduled(round) => set.experts[expert].round().is_some_and(|own| own < round).then_some(false),
                    ColdStage::Assigned | ColdStage::Claimed => {
                        (composable && self.conveyor.state(tier.layer, slot_expert).is_none()).then_some(true)
                    }
                },
            }
        };
        (0..lw.min(self.conveyor.slots()))
            .filter(|&slot| {
                self.conveyor.borrower(slot).is_none()
                    && !read_before(slot)
                    && self.lease_records.as_ref().is_none_or(|recs| {
                        lending.scratch_records(slot).all(|lent| {
                            u32::try_from(lent).is_ok_and(|record| recs.binary_search(&record).is_ok())
                        })
                    })
            })
            .filter_map(|slot| Some((after(slot)?, slot)))
            .min()
            .map(|(_, slot)| slot)
    }

    /// Whether round experts `chunk` of `layer` may be converted into their
    /// slots (`expert % lw`) now: none's slot carries stored bytes a convert
    /// after it would read. A slot an expert listed already carries is read
    /// by a round the device runs before (a layer's rounds are answered in
    /// device order); one an expert holds unlisted yields it (it is read
    /// again elsewhere); one being read holds the round until its read ends.
    /// A slot is lent and its rounds composed to need none of this
    /// ([`Self::lendable_slot`], [`compose_rounds`]), but for a round
    /// that could not be filled otherwise, or a failed step's experts moved
    /// to later steps.
    fn reclaim_slots(&mut self, slots: &[usize]) -> (bool, bool) {
        let mut free = true;
        let mut yielded = false;
        for &slot in slots {
            let Some((layer, borrower)) = self.conveyor.borrower(slot) else {
                continue;
            };
            match self.conveyor.state(layer, borrower) {
                Some(State::Listed { .. }) => {}
                Some(State::Held { .. }) => {
                    let index = self.tiers.iter().position(|tier| tier.layer == layer).expect("a carried expert's tier");
                    self.yield_record(index, borrower);
                    yielded = true;
                }
                Some(State::Reading { .. }) => free = false,
                None => unreachable!("scratch slot {slot} carries expert {borrower} of layer {layer}, which the conveyor does not"),
            }
        }
        (free, yielded)
    }

    /// Whether deferred expert `(set_idx, expert)` of `tier` comes from the
    /// host tier, taking no conveyor record: it has not yet been committed to
    /// a conveyor round (`fix_rounds`), and beside a host tier (where the
    /// device places), the tier keeps it whole or a landing into it is in
    /// flight (a read ahead's, `Scratch::awaited`), which the tier copy reads
    /// once landed, in a record the group may read (`Directory::tier_serves`:
    /// none a decode step cut in during the group landed). Once `fix_rounds`
    /// schedules an expert into a round (`ColdStage::Scheduled`), the tier
    /// copy list is already published and only the conveyor can deliver it.
    fn waits(&self, core: &Core, tier: &Tier, set_idx: usize, expert: usize) -> bool {
        tier.sets[set_idx].experts[expert].round().is_none()
            && copies_from_tier(core)
            && self.conveyor.serving.is_some_and(|serving| core.directory.tier_serves(core.stack(tier.layer), expert, serving.group.last()))
    }

    /// Whether the conveyor carries `staged`: a read of it, or its record,
    /// is the group's, which lands it into the host tier where it is read
    /// ([`Self::land_conveyed`]); the tier's cover reads none of these.
    pub(super) fn carries(&self, (layer, expert): Staged) -> bool {
        self.conveyor.state(layer, expert).is_some()
    }

    /// The deferred experts a step waits for while a landing into the host
    /// tier lands them ([`Self::waits`]): a read ahead's, which the watcher
    /// promotes to demand (`Prefetch::hasten`).
    pub(super) fn awaited<'a>(&'a self, core: &'a Core) -> impl Iterator<Item = Staged> + 'a {
        self.tiers.iter().flat_map(move |tier| {
            tier.deferred_experts()
                .filter(move |&(set_idx, expert)| self.waits(core, tier, set_idx, expert) && core.directory.lands(core.stack(tier.layer), expert))
                .map(move |(_, expert)| (tier.layer, expert))
        })
    }

    /// Land experts just read whole into the conveyor, `landed` (layer,
    /// expert, conveyor record), into the host tier from their conveyor
    /// records, beside a discrete device (where the device places): a
    /// prompt group's read is a background landing when free conveyor records
    /// strictly exceed the drive's measured knee (`knee_records`), OR when the
    /// conveyor itself exceeds the knee and the host tier still has empty ready
    /// slots beyond its reserve (`Directory::host_has_free_slot`) so filling
    /// unused RAM requires zero eviction, and the tier admits it
    /// (`Directory::claim_conveyed`). Runs at background priority
    /// (`Urgency::ahead`) and is cancellable if the conveyor needs the record
    /// or the prompt group ends. On the one store nothing lands from the
    /// conveyor: the group's last step seeds the store from the scratch slots
    /// its rounds converted into (`Directory::seed`), as it seeds the bank
    /// beside a tier.
    fn land_conveyed(&mut self, core: &mut Core, shared: &Shared, landed: Vec<(usize, usize, u32)>) {
        if core.extents.placer == crate::planning::Placer::Bank {
            return;
        }
        let reader = |tiers: &[Tier], layer: usize, expert: usize| {
            tiers.iter().find(|tier| tier.layer == layer).and_then(|tier| {
                tier.active_set(expert)
                    .and_then(|s| tier.sets[s].experts[expert].reader())
                    .or_else(|| tier.group_routes[expert].map(|route| route.last))
            })
        };
        let async_dma = core.extents.tier_copy_dma;
        if async_dma && self.converter.is_some() {
            // GPU-side `routed_round` converts cold conveyor reads directly on
            // `NativeQueue::Fill` (`serve_async_dma`) and warms `HostTier` via
            // async `LINK_D2H` write-back: burn zero CPU `HostCompute` threads.
            return;
        }
        let candidates = if async_dma {
            // On `tier_copy_dma`, EVERY conveyed NVMe read must be repacked on
            // the host into `HostTier` (no GPU `routed_round` exists), so also
            // retry any `State::Held` expert whose earlier host-tier claim was
            // `Short`.
            self.conveyor.held_without_landing()
        } else {
            landed
        };
        let knee = core.table.source().knee();
        let total_conveyor = self.conveyor.records();
        for (layer, expert, record) in candidates {
            let max_ahead = ahead_queue_bound(knee, core.layers[layer].expert_bytes(), shared.compute.workers());
            let read = reader(&self.tiers, layer, expert);
            let is_demand = read.is_some();
            if !(async_dma && is_demand) && shared.compute.ahead_queued() >= max_ahead {
                // Keep the already-read expert in `State::Held` so the next
                // tick (or `publish(L+1)`) converts it with zero duplicate NVMe
                // read; active demand can reclaim the record via
                // `evict_unowned_held` if needed.
                continue;
            }
            let stack = core.stack(layer);
            if !async_dma {
                let knee_records = knee.div_ceil(core.layers[layer].expert_bytes()) as usize;
                let free = self.conveyor.free_conveyor(layer, |r| Self::admits_conveyor(&self.conveyor, core, layer, r)).len();
                if free <= knee_records && !(total_conveyor > knee_records && core.directory.host_has_free_slot(stack)) {
                    continue;
                }
            }
            let grant = match core.directory.claim_conveyed(stack, expert, read) {
                Claim::Taken(grant) => grant,
                Claim::Kept(_) | Claim::Landing => {
                    if async_dma {
                        // Already resident or landing in `HostTier`; free the
                        // conveyor record immediately so it cannot leak.
                        self.conveyor.release_held(layer, expert);
                    }
                    continue;
                }
                Claim::Short if async_dma => {
                    // Both active prefill demand and proactive cross-layer
                    // lookahead rejected by `claim_conveyed` borrow a transient
                    // `Ready` slot so background CPU conversion can proceed
                    // without evicting hotter `Host::Kept` residents. If no
                    // transient slot is free yet, keep `State::Held` in the
                    // conveyor rather than discarding a completed NVMe read.
                    match core.directory.claim_landing_transient(stack, expert, Taking::Out) {
                        Claim::Taken(grant) => grant,
                        Claim::Kept(_) | Claim::Landing => {
                            self.conveyor.release_held(layer, expert);
                            continue;
                        }
                        Claim::Short => continue,
                    }
                }
                Claim::Short => continue,
            };
            let tier = grant.record();
            let pools = self.conveyor.pools();
            let landing = core.landing_from(grant, |pool| (&pools[pool], u64::from(record)));
            let ended = crate::experts::landing::Ended::new(shared.events());
            let urgency = if async_dma && is_demand {
                Urgency::streamed()
            } else {
                Urgency::ahead(Want::undated(0.))
            };
            // SAFETY: the read landed whole in conveyor record `record`,
            // which no read lands in until this landing ends; the tier
            // record was ready (no step reads it) when taken.
            let converting = unsafe {
                Converting::new(landing, urgency, shared.landings.clone(), ended.clone(), || {})
            };
            let cancel = converting.cancel_handle();
            shared.compute.submit(std::sync::Arc::new(converting));
            self.conveyor.land(ConveyorLanding { layer, expert, record, tier, read, ended, cancel });
        }
    }

    /// Learn the conveyor landings that ended: each landed tier record keeps
    /// its expert; each cancelled landing returns its tier record ready.
    /// On `tier_copy_dma`, immediately release the conveyor record once
    /// converted into `HostTier` so NVMe reads reuse it right away.
    /// How many ended.
    fn settle_landings(&mut self, core: &mut Core) -> usize {
        let landed = self.conveyor.landed();
        let async_dma = core.extents.tier_copy_dma;
        for landing in &landed {
            match landing.ended.get() {
                Some(true) => {
                    core.directory.landed_prompt(core.stack(landing.layer), HostRecord(landing.tier), landing.expert, landing.read);
                    if async_dma {
                        self.conveyor.release_held(landing.layer, landing.expert);
                    }
                }
                Some(false) => {
                    core.directory.unlanded(core.stack(landing.layer), HostRecord(landing.tier));
                    if async_dma {
                        self.conveyor.release_held(landing.layer, landing.expert);
                    }
                }
                None => unreachable!("conveyor::landed returns only ended landings"),
            }
        }
        landed.len()
    }

    /// Of the experts from tier `index` on that the device needs after its
    /// `(set_idx, expert)` and that hold a record `holds` accepts, the one it
    /// needs last: its tier's index and expert.
    fn latest_after(&self, index: usize, set_idx: usize, expert: usize, holds: impl Fn(&State) -> bool) -> Option<(usize, usize)> {
        let after = (index, self.tiers[index].order(set_idx, expert));
        self.tiers
            .iter()
            .enumerate()
            .skip(index)
            .flat_map(|(at, tier)| {
                (0..tier.group_routes.len()).map(move |other| {
                    let order = match tier.active_set(other) {
                        Some(other_set) => tier.order(other_set, other),
                        None => (tier.sets.len(), true, other / tier.layer_window, None, None),
                    };
                    ((at, order), at, other)
                })
            })
            .filter(|&(order, at, other)| {
                order > after && self.conveyor.state(self.tiers[at].layer, other).is_some_and(&holds)
            })
            .max_by_key(|&(order, ..)| order)
            .map(|(_, at, other)| (at, other))
    }

    /// Expert `expert` of tier `index` yields the record it holds unlisted
    /// (`Conveyor::yield_record`): it waits for one again, where a step
    /// reads it.
    fn yield_record(&mut self, index: usize, expert: usize) {
        let tier = &mut self.tiers[index];
        self.conveyor.yield_record(tier.layer, expert);
        if let Some(set_idx) = tier.active_set(expert) {
            if let SetSlot::Cold(cold) = &mut tier.sets[set_idx].experts[expert] {
                cold.read = ColdRead::Deferred;
            }
        }
    }

    /// Derive the minimal fixed-point subset of `0..lent` needed by the active
    /// prompt group on `Placer::Bank` (unified memory): only the conveyor
    /// records and compact scratch slots `0..max_missing` actually required by
    /// currently absent experts (closed under any expert evicted from a leased
    /// record), leaving all other `0..lent` records resident. Using compact
    /// scratch slots `0..max_missing` instead of scattered `expert % lw`
    /// prevents a small miss (e.g. `126/128` slots) from colliding across
    /// `0..lent` and evicting 20%+ of the resident bank to SSD. Returns `None`
    /// when a full `0..lent` lease is required (discrete `Placer::Tier`,
    /// unknown scratch geometry, or fixed point covering all `0..lent`).
    fn compute_lease_records(&self, core: &Core) -> Option<(Vec<u32>, bool)> {
        if core.extents.placer != crate::planning::Placer::Bank {
            return None;
        }
        let lending = self.conveyor.lending();
        if !lending.has_scratch() {
            return None;
        }
        let lender = lending.group;
        let lent = core.directory.host_lent(lender) as usize;
        let seeded_from = core.directory.seeded_from(lender);
        let one_place = self
            .conveyor
            .serving
            .is_some_and(|serving| serving.group.steps() == 1);
        // 1-place prompts bypass the bulk-prefill conveyor extension
        // `[seeded_from, lent)`, leaving hot decode residents in that slice
        // untouched.
        let lease_cap = if one_place && seeded_from < lent {
            seeded_from
        } else {
            lent
        };
        if lease_cap == 0 {
            return None;
        }
        let group_bounds = self
            .conveyor
            .serving
            .map(|serving| (serving.group.first(), serving.group.last()));
        let mut stack_missing = vec![0usize; core.stack_visits.len()];
        let mut max_missing = 0usize;
        let mut max_lw = 0usize;
        for stack in 0..core.stack_visits.len() {
            let rep = core.stack_rep(stack);
            let layer = &core.layers[rep];
            max_lw = max_lw.max(layer.layer_window);
            for expert in 0..layer.experts {
                let kept_for_group = matches!(core.directory.located(stack, expert), crate::experts::host_records::Located::Kept(_))
                    && group_bounds.is_none_or(|(first, last)| {
                        mapped_hit(core, rep, expert, first) && mapped_hit(core, rep, expert, last)
                    });
                if !kept_for_group {
                    stack_missing[stack] += 1;
                }
            }
            max_missing = max_missing.max(stack_missing[stack]);
        }
        let mut needed = std::collections::BTreeSet::<u32>::new();
        let mut scratch_slots = max_missing.min(max_lw);
        for slot in 0..scratch_slots {
            for r in lending.scratch_records(slot) {
                if r < lease_cap {
                    needed.insert(r as u32);
                }
            }
        }
        let mut conveyor_count = max_missing.min(self.conveyor.records());
        for r in lending.conveyor_records(conveyor_count) {
            if r < lease_cap {
                needed.insert(r as u32);
            }
        }
        // Fixed-point closure: claiming `r` may evict the expert kept at `r`,
        // growing its stack's miss count; expand only the compact scratch/conveyor
        // prefixes when `max_missing` rises.
        let mut inspected = std::collections::BTreeSet::<u32>::new();
        loop {
            if needed.len() >= lent {
                return None;
            }
            if needed.len() >= lease_cap && lease_cap < lent {
                return Some(((0..lease_cap as u32).collect(), false));
            }
            let pending: Vec<u32> = needed.difference(&inspected).copied().collect();
            if pending.is_empty() {
                break;
            }
            for r in pending {
                inspected.insert(r);
                if let Some((stack, expert)) = core.directory.host_kept_at(lender, r) {
                    if group_bounds.is_some_and(|(first, last)| {
                        let rep = core.stack_rep(stack);
                        !mapped_hit(core, rep, expert, first) || !mapped_hit(core, rep, expert, last)
                    }) {
                        continue;
                    }
                    stack_missing[stack] += 1;
                    if stack_missing[stack] > max_missing {
                        max_missing = stack_missing[stack];
                        let next_slots = max_missing.min(max_lw);
                        for slot in scratch_slots..next_slots {
                            for sr in lending.scratch_records(slot) {
                                if sr < lease_cap {
                                    needed.insert(sr as u32);
                                }
                            }
                        }
                        scratch_slots = next_slots;
                        let next_conveyor = max_missing.min(self.conveyor.records());
                        if next_conveyor > conveyor_count {
                            for cr in lending.conveyor_records(next_conveyor) {
                                if cr < lease_cap {
                                    needed.insert(cr as u32);
                                }
                            }
                            conveyor_count = next_conveyor;
                        }
                    }
                }
            }
        }
        Some((needed.into_iter().collect(), true))
    }

    /// Grant the group served its lease of what frees now
    /// (`Directory::lease`): the conveyor takes a record only once every
    /// lent record it lies across is the group's, and the scratch takes a
    /// convert only once the whole of it is ([`Self::leased`]). Its first
    /// request's grant comes before any hit is taken, and what lands after
    /// is mapped past the group, so no hit lies in a lent record ([`hit`]).
    /// A record still held (a copy reading or writing it, or a landing into
    /// it) is granted on a later pass, as what held it ends. Each expert the
    /// lease unmaps is unmapped for every step of the group on, which the
    /// device runs after every step that read its record, before any read
    /// lands in it. Returns `true` whenever any lease state changed (host
    /// records claimed/unmapped, lent staging drained, or bank records
    /// leased/released/queued-unpromoted) so callers propagate progress and
    /// wake `Residency::keep` / `LinkMover` for any newly queued write-backs.
    fn lease(&mut self, core: &mut Core, shared: &Shared) -> bool {
        let serving = self.conveyor.serving.expect("the conveyor leases for the group it serves");
        let lender = self.conveyor.lending().group;
        let was_leased = self.leased(core);
        let host_claimed_before = core.directory.host(lender).claimed();
        let backs_before = core.directory.backs_queued().len();
        // Evicting a colder kept record past the lent zone is safe only before
        // any tier of this group has taken a hit or a cut-in step has begun.
        let may_evict = self.tiers.is_empty();
        if self.lease_records.is_none() && may_evict {
            if let Some((records, compact)) = self.compute_lease_records(core) {
                self.lease_records = Some(records);
                self.compact_scratch = compact;
            }
        }
        let tier = core.groups[lender].tier.as_deref();
        let mut copy_fn = |src: u32, dst: u32| -> bool {
            let Some(tensors) = tier else {
                return false;
            };
            assert_ne!(src, dst, "lease relocation source and destination must differ ({src})");
            // Non-blocking hold across all tensors first: `Scratch::lease` runs
            // inside `residency` / `NoBlockingAllocationGuard`, where calling
            // `AdoptFence::wait` is forbidden. If any slab still has an
            // unsettled adoption copy, decline this relocation without copying
            // partial tensors.
            let mut pairs = Vec::with_capacity(tensors.len());
            for tensor in tensors {
                let (Some(s), Some(d)) = (
                    tensor.records.try_hold(u64::from(src)),
                    tensor.records.try_hold(u64::from(dst)),
                ) else {
                    return false;
                };
                pairs.push((s, d, tensor.records.bytes()));
            }
            for (s, d, bytes) in pairs {
                // SAFETY: `src != dst`, both views hold `bytes` settled
                // host-accessible bytes kept alive by `s` and `d`, `src` is an
                // unheld kept record (read-only), and `dst` is ready or an
                // unheld victim.
                unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), d.address().as_ptr(), bytes as usize) };
            }
            // Drain per-core x86 write-combining buffers (`Contract::Upload`)
            // before publishing `dst` in `slot_maps` or opening a GPU gate on
            // another core.
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            true
        };
        // On `Placer::Bank` (unified memory on both Vulkan and Metal), a lent
        // `Host::Kept` record still mapped to ANY live GPU step (earlier steps
        // `< serving.group.first()`, or live steps in/cut-in around
        // `serving.group` during a mid-group `!may_evict` lease extension)
        // must neither be CPU-relocated (`copy = None`) nor immediately
        // transitioned to `Host::Claimed` (which would admit conveyor `pread`s
        // or scratch converts directly over live GPU-readable bank bytes).
        // `LeaseBarrier` enforces both in `HostRecords::lease_records`,
        // deferring live-mapped records into `Host::Pending { ready_at }` until
        // `frontier >= ready_at`.
        let live = shared.steps.live();
        let frontier = live.start;
        let barrier = if core.extents.placer == crate::planning::Placer::Bank {
            let group_ready_at = (frontier < serving.group.first()).then_some(serving.group.first());
            let extended_end = live.end.max(serving.group.last() + 1);
            let extended_ready_at = (!may_evict && frontier < extended_end).then_some(extended_end);
            crate::experts::host_records::LeaseBarrier {
                frontier,
                group_ready_at,
                extended: &self.extended_lease_records,
                extended_ready_at,
            }
        } else {
            crate::experts::host_records::LeaseBarrier::NONE
        };
        let bank_no_copy = core.extents.placer == crate::planning::Placer::Bank
            && (!may_evict || barrier.has_live_readers());
        let copy = (tier.is_some() && !bank_no_copy)
            .then_some(&mut copy_fn as &mut dyn FnMut(u32, u32) -> bool);
        // Host-record leasing (including any host-record memcpy via `copy`) runs
        // completely outside `transport.registry` lock.
        let unmapped = core.directory.lease_host_records(
            lender,
            serving.group,
            self.lease_records.as_deref(),
            may_evict,
            copy,
            barrier,
        );
        let unmapped_any = !unmapped.is_empty();
        for (owner_stack, expert) in unmapped {
            for &visit in core.visits_of(owner_stack) {
                self.demote(visit, expert);
            }
        }
        // Detach hint ownership and free any landed speculative `Record::Staging`
        // slots inside `0..lent` BEFORE snapshotting `with_slot_reuse_status_waiting`
        // (no nested `transport.registry` lock). Speculative hints staged for a
        // future decode step that never ran (e.g. end of prior request) keep
        // `hint_owner_active == true` in `ExpertTransport`, which otherwise
        // makes `can_reuse` return `false` forever and deadlocks prefill.
        let drained_staging = core.directory.drain_lent_staging_with(|group, slot| {
            shared.transport.try_release_hint_slot(DestSlot { group, slot })
        });
        // Snapshot bank slot reuse in O(lent) under a narrow `transport.registry`
        // guard (arming an unpin wakeup if any `0..lent` slot is currently
        // `SlotReuse::Pinned`), then release the guard before exit/unmap/bank-lease
        // work.
        let mut bank_progressed = false;
        if let Some((group, records)) = core.directory.bank_lent_range() {
            let reusable: Vec<bool> = shared.transport.with_slot_reuse_status_waiting(|status| {
                (0..records)
                    .map(|slot| status(DestSlot { group, slot }) == crate::experts::transport::SlotReuse::Reusable)
                    .collect()
            });
            bank_progressed = core.directory.lease_bank_records(lender, serving.group, &reusable);
        }
        let host_progressed = unmapped_any || core.directory.host(lender).claimed() != host_claimed_before;
        let backs_grew = core.directory.backs_queued().len() != backs_before;
        let now_leased = self.leased(core);
        (now_leased && !was_leased) || host_progressed || drained_staging || bank_progressed || backs_grew
    }

    /// Whether the group served holds every record the scratch lies in (on
    /// the one store the lent host records, beside a host tier the bank's,
    /// `Directory::leased`): its slots take no convert before.
    fn leased(&self, core: &Core) -> bool {
        self.conveyor.serving.is_some()
            && core.directory.leased_records(self.conveyor.lending().group, self.lease_records.as_deref())
    }

    /// Whether an active prompt group is currently blocked waiting to acquire
    /// its lent bank/host records (e.g. behind in-flight promotion or write-back
    /// copies on `LinkMover`).
    pub(super) fn awaiting_lease(&self, core: &Core) -> bool {
        self.conveyor.serving.is_some() && !self.leased(core)
    }

    /// Give each of `opened.cold` of tier `index`'s pass set `set_idx` its
    /// scratch slot, slot `e % lw` of the scratch the lender lends the group,
    /// once the group holds every record it lies in: whether every one has
    /// its slot.
    #[allow(clippy::too_many_arguments)]
    fn claim_scratch(&mut self, index: usize, set_idx: usize, window: u64, sequence: Step, opened: &mut Opened, core: &mut Core, shared: &Shared, progressed: &mut bool) -> bool {
        let layer = self.tiers[index].layer;
        let lw = self.tiers[index].layer_window;
        let win_start = window as usize * lw;
        let win_end = (win_start + lw).min(self.tiers[index].sets[set_idx].experts.len());
        loop {
            // Reconcile any expert in this pass set & window whose host record
            // was unmapped (e.g., by an earlier partial lease extension or
            // delayed claim) or whose cold assignment has no scratch slot yet.
            let mut adopted = false;
            for expert in win_start..win_end {
                let needs_adopt = match &self.tiers[index].sets[set_idx].experts[expert] {
                    SetSlot::Hit => !mapped_hit(core, layer, expert, sequence),
                    SetSlot::Cold(cold) => {
                        !cold.has_scratch()
                            && !opened.cold.contains(&expert)
                            && (cold.reader <= sequence || opened.routed.contains(&expert))
                    }
                    SetSlot::Unrouted => false,
                };
                if needs_adopt {
                    if let Some(at) = opened.hits.iter().position(|&(hit, _)| hit == expert) {
                        opened.hits.swap_remove(at);
                    }
                    let range = self.tiers[index].sets[set_idx].range.clone();
                    for request in self.tiers[index].places[range].iter_mut().flatten() {
                        if let Some(at) = request.hits.iter().position(|&(hit, _)| hit == expert) {
                            request.hits.swap_remove(at);
                        }
                        if let Some(at) = request.cold.iter().position(|&c| c == expert) {
                            request.cold.swap_remove(at);
                        }
                    }
                    if !opened.cold.contains(&expert) {
                        opened.cold.push(expert);
                    }
                    let carried = self.conveyor.state(layer, expert).is_some()
                        && !self.tiers[index].sets[..set_idx].iter().any(|earlier| earlier.experts[expert].is_cold());
                    self.tiers[index].sets[set_idx].assign(expert, sequence, carried);
                    adopted = true;
                }
            }

            if self.compact_scratch {
                for &expert in &opened.cold {
                    if self.tiers[index].sets[set_idx].experts[expert]
                        .cold()
                        .is_some_and(|cold| cold.scratch_slot.is_some())
                    {
                        continue;
                    }
                    let mut used = vec![false; lw];
                    for other in win_start..win_end {
                        if let Some(slot) = self.tiers[index].sets[set_idx].experts[other]
                            .cold()
                            .and_then(|cold| cold.scratch_slot)
                        {
                            if slot < lw {
                                used[slot] = true;
                            }
                        }
                    }
                    let lending = self.conveyor.lending();
                    let lender = lending.group;
                    let lent = core.directory.host_lent(lender) as usize;
                    let slot = (0..lw)
                        .filter(|&s| !used[s])
                        .min_by_key(|&s| {
                            let all_leased = self.lease_records.as_ref().is_none_or(|target| {
                                lending.scratch_records(s).all(|r| r >= lent || target.binary_search(&(r as u32)).is_ok())
                            });
                            let has_kept = lending
                                .scratch_records(s)
                                .any(|r| r < lent && core.directory.host_kept_at(lender, r as u32).is_some());
                            (!all_leased, has_kept, s)
                        })
                        .expect("at most layer_window cold experts in one window");
                    self.tiers[index].sets[set_idx].set_scratch_slot(layer, expert, slot);
                }
            }

            let mut extra = Vec::new();
            if let Some(target) = self.lease_records.as_ref() {
                let lending = self.conveyor.lending();
                let lent = core.directory.host_lent(lending.group) as usize;
                for &expert in &opened.cold {
                    let slot = self.tiers[index].sets[set_idx].experts[expert].scratch_slot(expert, lw);
                    for r in lending.scratch_records(slot) {
                        if r < lent && target.binary_search(&(r as u32)).is_err() {
                            extra.push(r as u32);
                        }
                    }
                }
                if !opened.cold.is_empty() && self.conveyor.records() > 0 {
                    // Lease enough conveyor records to fill a complete round
                    // without relying on borrowed scratch slots (a single-round
                    // or final-round window has no lendable scratch slots, and
                    // listing fewer than `chunk.len()` experts deadlocks if no
                    // further conveyor records are leased).
                    let needed_conveyor = opened
                        .cold
                        .len()
                        .min(core.extents.round_records)
                        .min(self.conveyor.records());
                    for r in lending.conveyor_records(needed_conveyor) {
                        if r < lent && target.binary_search(&(r as u32)).is_err() {
                            extra.push(r as u32);
                        }
                    }
                }
            }
            if !extra.is_empty() {
                extra.sort_unstable();
                extra.dedup();
                if let Some(target) = self.lease_records.as_mut() {
                    target.extend_from_slice(&extra);
                    target.sort_unstable();
                    target.dedup();
                }
                self.extended_lease_records.extend_from_slice(&extra);
                self.extended_lease_records.sort_unstable();
                self.extended_lease_records.dedup();
                *progressed |= self.lease(core, shared);
                continue;
            }
            if !self.leased(core) {
                *progressed |= self.lease(core, shared);
                if !self.leased(core) {
                    return false;
                }
                *progressed = true;
                continue;
            }
            if !adopted {
                break;
            }
        }
        for &expert in &opened.cold {
            self.tiers[index].sets[set_idx].claim_scratch(layer, expert);
        }
        true
    }

    /// Take the request `at` its point from chain place `place` at `window`,
    /// its window's round 0 arrived at `arrived`, the device past every point
    /// before it: the request window served from now ([`Self::carry`]). None
    /// once its tier went with its layer: nothing waits for it.
    pub(super) fn arrived(
        &mut self,
        at: At,
        place: usize,
        window: u64,
        arrived: Instant,
        core: &mut Core,
        shared: &Shared,
    ) -> Option<Serve> {
        let index = self.tiers.iter().position(|tier| (tier.group, tier.layer) == (at.point.group, at.point.layer))?;
        let (set_index, _, _) = self.tiers[index].cursor?;
        self.advance_open_set(index, set_index, core, shared);
        let tier = &mut self.tiers[index];
        let set = tier.sets[set_index].range.clone();
        let next_set_start = tier.sets.get(set_index + 1).map(|next| next.range.start);
        let request = if window + 1 < tier.windows {
            tier.places[place].as_ref().cloned()?
        } else {
            tier.places[place].take()?
        };
        tier.advance_cursor();
        Some(Serve {
            at,
            place,
            set_index,
            window,
            set,
            next_set_start,
            arrived,
            stage: RequestStage::Arrived { request },
        })
    }

    /// The step of the request `at` its point from chain place `place` at
    /// `window` ended before its round 0 arrived (a device error): its
    /// unconverted experts are the next routing step's in its pass set, and its
    /// failure is recorded and published.
    pub(super) fn unarrived(&mut self, at: At, place: usize, window: u64, core: &mut Core, shared: &Shared) {
        let Point { group, layer, sequence, .. } = at.point;
        if let Some(index) = self.tiers.iter().position(|tier| (tier.group, tier.layer) == (group, layer)) {
            if let Some((set_index, _, _)) = self.tiers[index].cursor {
                self.advance_open_set(index, set_index, core, shared);
                let set = self.tiers[index].sets[set_index].range.clone();
                let lw = self.tiers[index].layer_window;
                if let Some(request) = self.tiers[index].places[place].take() {
                    self.tiers[index].advance_cursor();
                    self.tiers[index].served_windows += (self.tiers[index].windows - window) as usize;
                    if place + 1 == set.end {
                        self.ring.finish_active_producer(group, layer, set.start, window);
                        self.flush_pending_window_resets(core);
                    }
                    let forfeited = (window == 0)
                        .then(|| request.hits.iter().map(|&(expert, _)| expert).collect::<Vec<_>>())
                        .unwrap_or_default()
                        .into_iter()
                        .chain(request.cold.into_iter().filter(|&expert| expert / lw >= window as usize));
                    self.forfeit(index, set_index, place, forfeited, core);
                }
            }
        }
        fail(core, shared, sequence, format!("step {sequence} ended before its scratch round 0"));
    }

    /// Carry `serve` as far as it goes without waiting, each stage on its
    /// own events: its seeding, by a group's last step; the landings into
    /// the host tier of its cold experts (their ends); then each round,
    /// answered once the experts it lists are whole in their conveyor
    /// records (reads' ends, the queue's completions), its records free
    /// once the device arrives at the round after. The request, none once
    /// served whole or failed, and whether it moved.
    pub(super) fn carry(
        &mut self,
        serve: Serve,
        core: &mut Core,
        prefetch: &mut Prefetch,
        ledger: &mut crate::experts::interest::Ledger,
        shared: &Shared,
    ) -> (Option<Serve>, bool) {
        let Serve { at, place, set_index, window, set, next_set_start, arrived, mut stage } = serve;
        let Point { group, layer, .. } = at.point;
        let mut moved = false;
        loop {
            // The tier went with its layer (`advance`): the device is past
            // it, which only a step that failed passes without its rounds
            // answered, so nothing waits.
            let Some(index) = self.tiers.iter().position(|tier| (tier.group, tier.layer) == (group, layer)) else {
                if let RequestStage::Awaiting(opened) = stage {
                    if let Some(pass_key) = opened.pass_key {
                        self.ring.finish_producer(pass_key.generation);
                        if !self.ring.has_published(pass_key.generation) {
                            self.ring.close_readers(pass_key.generation);
                        }
                        self.flush_pending_window_resets(core);
                    }
                }
                return (None, true);
            };
            stage = match stage {
                RequestStage::Arrived { request } => {
                    RequestStage::Awaiting(self.opened(at, window, arrived, request, core, shared))
                }
                RequestStage::Awaiting(mut opened) => {
                    if core.extents.tier_copy_dma {
                        match self.serve_async_dma(at, place, set_index, window, &set, arrived, index, &mut opened, core, prefetch, ledger, shared) {
                            AsyncServe::Done => {
                                self.tiers[index].served_windows += 1;
                                return (None, true);
                            }
                            AsyncServe::Waiting(progressed) => {
                                return (
                                    Some(Serve { at, place, set_index, window, set, next_set_start, arrived, stage: RequestStage::Awaiting(opened) }),
                                    moved | progressed,
                                )
                            }
                        }
                    }
                    let mut claim_progressed = false;
                    match self.await_landings(layer, &opened.cold, core, prefetch, ledger, shared)
                        && self.claim_scratch(index, set_index, window, at.point.sequence, &mut opened, core, shared, &mut claim_progressed)
                    {
                        true => RequestStage::Rounds(self.fix_rounds(at, set_index, window, opened, core, shared)),
                        false => {
                            return (
                                Some(Serve { at, place, set_index, window, set, next_set_start, arrived, stage: RequestStage::Awaiting(opened) }),
                                moved | claim_progressed,
                            )
                        }
                    }
                }
                RequestStage::Rounds(mut rounds) => {
                    let before = rounds.round;
                    if self.round(at, place, set_index, window, &set, next_set_start, &mut rounds, core, prefetch, ledger, shared) {
                        self.finish(at, place, set_index, window, arrived, index, rounds, core, shared);
                        return (None, true);
                    }
                    let answered = rounds.round != before;
                    return (
                        Some(Serve { at, place, set_index, window, set, next_set_start, arrived, stage: RequestStage::Rounds(rounds) }),
                        moved | answered,
                    );
                }
            };
            moved = true;
        }
    }

    /// The request window `at`, arrived: slice its cold experts to `window`,
    /// carry what freed records allow, and count its arrival.
    fn opened(&mut self, at: At, window: u64, arrived: Instant, request: Request, core: &mut Core, shared: &Shared) -> Opened {
        let Point { group, layer, sequence, .. } = at.point;
        let lw = core.layers[layer].layer_window;
        let Request { routed, hits, cold, .. } = request;
        let hits = if window == 0 { hits } else { Vec::new() };
        let cold = cold.into_iter().filter(|&expert| expert / lw == window as usize).collect::<Vec<_>>();
        // What the records freed since let the conveyor carry, this
        // request's deferred experts among them.
        self.convey(core, shared);
        // The device's time since the group's request before this one was
        // served whole is that request's compute (`Telemetry::arrived`).
        // Each round's list is free to write: this first round arrived past
        // every reader of the lists, staging and conveyor before it.
        shared.telemetry.arrived(group, arrived);
        if window == 0 {
            self.mark_at(shared, layer, Mark::Arrived(sequence), arrived);
        }
        Opened { routed, hits, cold, pass_key: None, ring_slots: None, gpu_fill_sync: None, unpublished_copies: Vec::new() }
    }

    /// Serve a prefill scratch request on `tier_copy_dma` (Pillars A + B):
    /// 1. Ensure the prompt group's `0..lent` lease is held.
    /// 2. Wait for every cold expert in `opened.cold` to be in `HostTier`
    ///    (either already cached, hastened from `Prefetch`, or read via
    ///    `Conveyor` and host-repacked by `shared.compute` `Converting`),
    ///    holding each `HostRecord` as soon as it lands so `refill_tier` can
    ///    never evict it mid-layer.
    /// 3. Allocate `opened.cold.len()` dynamic slots from `ScratchRing`
    ///    (wrapping inside existing `0..lent`, `0 B` extra VRAM).
    /// 4. Write dynamic slots into `core.layers[layer].windows[window]`.
    /// 5. Compute seeds on the group's last step (using dynamic ring slots).
    /// 6. Post ONE `TransferPriority::PrefillFill` batch to `Copies`
    ///    (`HostTier -> ScratchRing` H2D + `ScratchRing -> Bank` seed D2D +
    ///    `Signal` for `commits`), or publish `None` sync when 0 copies are
    ///    needed.
    #[allow(clippy::too_many_arguments)]
    fn serve_async_dma(
        &mut self,
        at: At,
        place: usize,
        set_index: usize,
        window: u64,
        set: &std::ops::Range<usize>,
        arrived: Instant,
        index: usize,
        opened: &mut Opened,
        core: &mut Core,
        prefetch: &mut Prefetch,
        ledger: &mut crate::experts::interest::Ledger,
        shared: &Shared,
    ) -> AsyncServe {
        let point = at.point;
        let Point { layer, sequence, .. } = point;
        let lw = core.layers[layer].layer_window;
        let scratch_group = self.conveyor.serving.expect("a scratch request's group is served").group;
        let last = scratch_group.last();

        let pass_key = opened
            .pass_key
            .unwrap_or_else(|| self.ring.begin_or_get_generation(point.group, layer, set.start, window));
        opened.pass_key = Some(pass_key);

        // Fail promptly if the step ended due to a device error.
        if shared.steps.ended(sequence) {
            opened.ring_slots = None;
            if place + 1 == set.end {
                self.ring.finish_producer(pass_key.generation);
            }
            if !self.ring.has_published(pass_key.generation) {
                self.ring.close_readers(pass_key.generation);
            }
            self.flush_pending_window_resets(core);
            let remaining = self.tiers[index]
                .places[place]
                .take()
                .map(|request| request.cold.into_iter().filter(|&expert| expert / lw > window as usize).collect::<Vec<_>>())
                .unwrap_or_default();
            let forfeited = opened
                .hits
                .iter()
                .map(|&(expert, _)| expert)
                .chain(opened.cold.iter().copied())
                .chain(remaining);
            self.forfeit(index, set_index, place, forfeited, core);
            shared.telemetry.served_whole(None);
            fail(core, shared, sequence, format!("step {sequence} ended while awaiting async prefill fill at layer {layer}"));
            return AsyncServe::Done;
        }

        let mut progressed = false;
        // 1. Settle prefetch & conveyor reads/landings and ensure lease is held.
        let _ = self.await_landings(layer, &opened.cold, core, prefetch, ledger, shared);
        progressed |= self.convey(core, shared);
        if !self.leased(core) {
            progressed |= self.lease(core, shared);
            if !self.leased(core) {
                return AsyncServe::Waiting(progressed);
            }
            progressed = true;
        }

        // Check for NVMe read failures on any cold expert.
        if let Some(reason) = opened
            .cold
            .iter()
            .find_map(|&expert| self.tiers[index].sets[set_index].experts[expert].failure().map(str::to_owned))
        {
            opened.ring_slots = None;
            if place + 1 == set.end {
                self.ring.finish_producer(pass_key.generation);
            }
            if !self.ring.has_published(pass_key.generation) {
                self.ring.close_readers(pass_key.generation);
            }
            self.flush_pending_window_resets(core);
            let remaining = self.tiers[index]
                .places[place]
                .take()
                .map(|request| request.cold.into_iter().filter(|&expert| expert / lw > window as usize).collect::<Vec<_>>())
                .unwrap_or_default();
            let forfeited = opened
                .hits
                .iter()
                .map(|&(expert, _)| expert)
                .chain(opened.cold.iter().copied())
                .chain(remaining);
            self.forfeit(index, set_index, place, forfeited, core);
            shared.telemetry.served_whole(None);
            fail(core, shared, sequence, reason);
            return AsyncServe::Done;
        }

        // 2. Reserve `ScratchRing` slots for `opened.cold` once, populating
        //    `WindowTable` before streaming any H2D DMA batches.
        if opened.ring_slots.is_none() {
            let form = core.layers[layer].scratch_form.clone();
            if !self.ring.can_alloc(&form, lw, opened.cold.len()) {
                return AsyncServe::Waiting(progressed);
            }
            let slots = self.ring.alloc(pass_key, &form, lw, opened.cold.len());
            for &expert in &opened.cold {
                self.tiers[index].sets[set_index].claim_scratch(layer, expert);
                self.tiers[index].sets[set_index].mark_tiered(layer, expert);
            }
            if window == 0 {
                for &(expert, _) in &opened.hits {
                    core.layers[layer].windows[0].store(expert, -2);
                }
            }
            let mut entries = Vec::with_capacity(opened.cold.len());
            for (&expert, slot) in opened.cold.iter().zip(slots.into_iter()) {
                self.tiers[index].sets[set_index].set_ring_slot(layer, expert, slot);
                core.layers[layer].windows[window as usize].store(expert, slot as i32);
                entries.push((expert, slot, false));
            }
            opened.ring_slots = Some(entries);
            progressed = true;
        }

        // 3. Stream any not-yet-posted cold experts:
        //    - `HostTier` hits (`hold_tier_or_revive`): H2D DMA via `Copies`
        //      (`PrefillFill`), zero conversion, preserves Request-2 reuse.
        //    - Cold NVMe reads (`State::Held { record }`) when a GPU
        //      `PrefillConverter` is present: non-spinning `routed_round` on
        //      `NativeQueue::Fill` directly into `ScratchRing` (zero CPU
        //      repacking, zero extra VRAM). Raw conveyor records stay held
        //      until `routed_round` completes in `settle_prefill_copies`.
        let mut need_convey = false;
        let mut batch_ready: Vec<(usize, HostRecord, usize)> = Vec::new();
        let stack = core.stack(layer);
        let mut batch_gpu: Vec<(usize, usize, u32, usize)> = Vec::new(); // (entry_idx, expert, conveyor_rec, ring_slot)
        let mut remaining_unposted_gpu = 0usize;
        let gpu_max = self.converter.as_ref().map_or(0, |c| c.max_batch(layer));
        {
            let entries = opened.ring_slots.as_mut().expect("ring_slots initialized above");
            for (entry_idx, &mut (expert, slot, ref mut posted)) in entries.iter_mut().enumerate() {
                if *posted {
                    continue;
                }
                // `PrefillFill` copies from `HostTier` via host-side `Copies`
                // (never the GPU slab table), so any `Host::Kept` record is
                // immediately readable regardless of `whole.from.step()`
                // (newly grown host-tier slots joined during cold prefill have
                // `from.step() > last`, which would make `hold_for_pass` return
                // `None` and livelock against `Claim::Kept`).
                if let Some(record) = core.directory.hold_tier_or_revive(stack, expert) {
                    *posted = true;
                    batch_ready.push((expert, record, slot));
                    progressed = true;
                } else if gpu_max > 0 {
                    remaining_unposted_gpu += 1;
                    if batch_gpu.len() < gpu_max
                        && matches!(self.conveyor.state(layer, expert), Some(State::Held { .. }))
                    {
                        if let Some(&State::Held { record }) = self.conveyor.state(layer, expert) {
                            batch_gpu.push((entry_idx, expert, record, slot));
                        }
                    } else if core.directory.located(stack, expert) == crate::experts::host_records::Located::Lacked
                        && self.conveyor.state(layer, expert).is_none()
                    {
                        if let SetSlot::Cold(cold) = &mut self.tiers[index].sets[set_index].experts[expert] {
                            if !matches!(cold.read, ColdRead::Deferred | ColdRead::Failed(_)) {
                                cold.read = ColdRead::Deferred;
                                need_convey = true;
                            }
                        }
                    }
                } else if core.directory.located(stack, expert) == crate::experts::host_records::Located::Lacked
                    && self.conveyor.state(layer, expert).is_none()
                {
                    // Self-heal: if an expert was evicted before we held it, mark
                    // it deferred so `convey` reads it from NVMe immediately.
                    if let SetSlot::Cold(cold) = &mut self.tiers[index].sets[set_index].experts[expert] {
                        if !matches!(cold.read, ColdRead::Deferred | ColdRead::Failed(_)) {
                            cold.read = ColdRead::Deferred;
                            need_convey = true;
                        }
                    }
                }
            }
        }
        // Coalesce GPU conversion into full waves (`>= gpu_max`), tail wave
        // (`batch_gpu.len() == remaining_unposted_gpu`), or conveyor-pressure
        // flush (no free conveyor records left) so we never launch thousands of
        // tiny 1-expert `routed_round` kernels per prefill.
        let conveyor_full = !batch_gpu.is_empty()
            && self.conveyor.free_conveyor(layer, |r| Self::admits_conveyor(&self.conveyor, core, layer, r)).is_empty();
        let should_flush_gpu = !batch_gpu.is_empty()
            && (batch_gpu.len() >= gpu_max
                || batch_gpu.len() == remaining_unposted_gpu
                || conveyor_full);
        if should_flush_gpu {
            let converter = self.converter.as_ref().expect("gpu_max > 0 implies converter");
            let pairs: Vec<(u32, usize)> = batch_gpu.iter().map(|&(_, _, rec, slot)| (rec, slot)).collect();
            match converter.try_submit(&crate::experts::gpu_convert::GpuConvertBatch { layer, pairs }) {
                Ok(Some(completion)) => {
                    let entries = opened.ring_slots.as_mut().expect("ring_slots initialized above");
                    let tier_ref = &self.tiers[index];
                    let mut converted = Vec::with_capacity(batch_gpu.len());
                    for &(entry_idx, expert, _, ring_slot) in &batch_gpu {
                        // Transition `State::Held -> State::Listed` so
                        // `convey()` and `advance()` can NEVER steal or
                        // overwrite the raw conveyor record while `routed_round`
                        // is reading it on the GPU.
                        self.conveyor.list(layer, expert);
                        entries[entry_idx].2 = true;
                        let read = tier_ref.sets[set_index].experts[expert]
                            .reader()
                            .or_else(|| tier_ref.group_routes[expert].map(|route| route.last));
                        converted.push((expert, ring_slot, read));
                    }
                    self.ring.record_gpu_convert(pass_key.generation);
                    self.in_flight_gpu_converts.push(InFlightGpuConvert {
                        generation: pass_key.generation,
                        layer,
                        experts: converted,
                        completion,
                    });
                    progressed = true;
                }
                Ok(None) => {
                    // Both double-buffered converter slots are busy; retry once
                    // an in-flight batch settles.
                }
                Err(error) => {
                    for (_, rec, _) in batch_ready {
                        core.directory.unhold_tier(stack, rec);
                    }
                    opened.ring_slots = None;
                    // Always quarantine the generation on converter submission
                    // or issue failure so uncertain GPU state never frees
                    // `ScratchRing` or raw `Conveyor` records prematurely.
                    self.ring.quarantine(pass_key.generation);
                    fail(core, shared, sequence, format!("gpu prefill convert submit failed: {error}"));
                    return AsyncServe::Done;
                }
            }
        }
        // Poll latest submitted `NativeQueue::Fill` fence for this generation
        // (zero CUDA driver calls inside `no_blocking_allocation`).
        let mut waiting_gpu_submit = false;
        for convert in &self.in_flight_gpu_converts {
            if convert.generation == pass_key.generation && convert.layer == layer {
                match convert.completion.poll_submitted() {
                    Ok(Some(Some(sync))) => opened.gpu_fill_sync = Some(sync),
                    Ok(Some(None)) => {}
                    Ok(None) => waiting_gpu_submit = true,
                    Err(error) => {
                        for (_, rec, _) in batch_ready {
                            core.directory.unhold_tier(stack, rec);
                        }
                        opened.ring_slots = None;
                        self.ring.quarantine(pass_key.generation);
                        fail(core, shared, sequence, format!("gpu prefill convert submit failed: {error}"));
                        return AsyncServe::Done;
                    }
                }
            }
        }
        let all_posted = opened
            .ring_slots
            .as_ref()
            .expect("ring_slots initialized above")
            .iter()
            .all(|&(_, _, posted)| posted)
            && !waiting_gpu_submit;
        if need_convey {
            progressed |= self.convey(core, shared);
        }
        if !all_posted && batch_ready.is_empty() {
            return AsyncServe::Waiting(progressed);
        }

        // 4. Compute seeds on the group's last step once all cold experts are posted.
        let group = core.layers[layer].group;
        let mut seed_copies: Vec<(usize, usize)> = Vec::new(); // (ring_slot, bank_record)
        let mut seeded = 0u64;
        if all_posted && sequence == last {
            if window == 0 {
                let tier = &self.tiers[index];
                let tier_routed = tier.pe_routed();
                let read = tier_routed.iter().map(|&(expert, ..)| expert).collect::<Vec<_>>();
                let set_experts = &tier.sets[set_index].experts;
                let filled = |expert: usize| set_experts[expert].is_cold() && !set_experts[expert].is_failed();
                // Under async `tier_copy_dma`, `Copies` runs on `NativeQueue::Transfer`
                // without a `Compute -> Transfer` barrier against other layers'
                // in-flight `Pass` readers: seed strictly into `Record::Free`
                // slots that are also unpinned/unquarantined in `ExpertTransport`.
                // On `tier_copy_dma`, `PrefillFill` runs D2D seed copies on
                // `NativeQueue::Transfer`: allow replacing a `Record::Held`
                // slot ONLY when it is proven reader-free (no `ExpertTransport`
                // consumer lease, same layer so no other layer's active pass
                // can read it, and every earlier step before `scratch_group`
                // is already past `layer`). `pinned` (`&read`) already protects
                // every hit of `layer` in the current prompt.
                let (seeds, evicted) = shared.transport.with_slot_reuse(|can_reuse| {
                    let mut bank_info = |g: usize, slot: usize| -> bool {
                        if !can_reuse(DestSlot { group: g, slot }) {
                            return false;
                        }
                        let Some((owner, exp)) = core.directory.bank_held_at(g, slot) else {
                            return true;
                        };
                        owner == stack
                            && core.visits_of(owner).iter().all(|&visit| {
                                shared.steps.served(
                                    core.directory.bank_map_from(owner, exp),
                                    scratch_group.first(),
                                    visit,
                                    at.point,
                                )
                            })
                    };
                    // Snapshot reader-safety per record before borrowing `core.directory` mutably.
                    let count = core.directory.bank_record_count(group);
                    let safe: Vec<bool> = (0..count).map(|slot| bank_info(group, slot)).collect();
                    core.directory.seed_with(
                        at.point,
                        scratch_group,
                        stack,
                        &tier_routed,
                        &read,
                        filled,
                        SeedMode::AllowEvict,
                        |g, slot| g == group && safe.get(slot).copied().unwrap_or(false),
                    )
                });
                for (owner_stack, expert) in evicted {
                    for &visit in core.visits_of(owner_stack) {
                        self.demote(visit, expert);
                    }
                }
                self.tiers[index].seeds = Some(seeds);
            }
            let tier = &self.tiers[index];
            for &(expert, bank_record) in tier.seeds.as_deref().unwrap_or(&[]) {
                if expert / lw == window as usize
                    && tier.sets[set_index].experts[expert].has_scratch()
                    && !tier.sets[set_index].experts[expert].is_failed()
                {
                    if let Some(ring_slot) = tier.sets[set_index].experts[expert].ring_slot() {
                        seed_copies.push((ring_slot, bank_record.index()));
                    }
                }
            }
            seeded = seed_copies.len() as u64;
        }

        // 5. Build a `TransferPriority::PrefillFill` batch on `Copies`:
        //    - Phase 1: `HostTier -> ScratchRing` H2D copies for `batch_ready`
        //    - Phase 2 (final batch only): `ScratchRing -> Bank` D2D copies for
        //      seeded experts + `Signal` writing `commits[bank_record] = low_word(sequence)`
        let mut items: Vec<BatchItem> = Vec::new();
        if !batch_ready.is_empty() || !seed_copies.is_empty() {
            let scratch_tensors = core.layers[layer]
                .scratch_tensors
                .as_ref()
                .expect("tier_copy_dma layer holds scratch_tensors");
            let tier_tensors = core.groups[group]
                .tier
                .as_ref()
                .expect("tier_copy_dma group holds host tier tensors");
            for &(_, tier_rec, ring_slot) in &batch_ready {
                for (t_idx, (tier_tensor, scratch_tensor)) in tier_tensors.iter().zip(scratch_tensors.iter()).enumerate() {
                    let src = tier_tensor.records.tensor(u64::from(tier_rec.0)).clone();
                    let dst = scratch_tensor
                        .slice_leading(ring_slot as u64, ring_slot as u64 + 1)
                        .unwrap_or_else(|error| panic!("layer {layer} tensor {t_idx} scratch slice {ring_slot}: {error}"));
                    let bytes = dst.byte_len();
                    items.push(BatchItem::Run(Run {
                        source: src,
                        source_offset: 0,
                        destination: dst,
                        destination_offset: 0,
                        bytes,
                    }));
                }
            }
            if !seed_copies.is_empty() {
                let commits_tensor = core.groups[group].commits.tensor().clone();
                let seq_low = low_word(sequence);
                for &(ring_slot, bank_record) in &seed_copies {
                    for (t_idx, scratch_tensor) in scratch_tensors.iter().enumerate() {
                        let src = scratch_tensor
                            .slice_leading(ring_slot as u64, ring_slot as u64 + 1)
                            .unwrap_or_else(|error| panic!("layer {layer} seed scratch slice {ring_slot}: {error}"));
                        let dst = core.groups[group].bank_view(t_idx, bank_record);
                        let bytes = src.byte_len();
                        items.push(BatchItem::Run(Run {
                            source: src,
                            source_offset: 0,
                            destination: dst,
                            destination_offset: 0,
                            bytes,
                        }));
                    }
                    items.push(BatchItem::Signal(Signal {
                        word: commits_tensor.clone(),
                        index: bank_record as u64,
                        value: seq_low,
                    }));
                }
            }
        }

        let held_records: Vec<(usize, HostRecord)> = batch_ready.into_iter().map(|(_, rec, _)| (layer, rec)).collect();
        if items.is_empty() {
            for (l, rec) in held_records {
                core.directory.unhold_tier(core.stack(l), rec);
            }
            if all_posted {
                // If earlier partial `Copies` H2D batches of THIS step were
                // posted with `publish_sync == false`, wait for those exact
                // tickets to finish before publishing `PrefillReady` without a
                // `Copies` `TransferSync` fence. Earlier steps in the same pass
                // set already published their own `TransferSync` (which
                // `enqueue_prefill_dma` waits on via GPU semaphore), so a
                // zero-copy sibling never stalls on their in-flight DMA.
                if !self.ring.copies_settled(pass_key.generation, &opened.unpublished_copies) {
                    return AsyncServe::Waiting(progressed);
                }
                opened.unpublished_copies.clear();
                self.ring.mark_published(pass_key.generation);
                let syncs = opened.gpu_fill_sync.take().into_iter().collect();
                shared
                    .transport
                    .publish_prefill_sync(layer, sequence, window, pass_key.generation, syncs);
            }
        } else {
            let copier = self.copier.as_ref().expect("tier_copy_dma holds Copies handle");
            // If this final batch copies GPU-converted `ScratchRing` slots into
            // `Bank` (seeds), chain `Copies` after `NativeQueue::Fill`'s
            // `gpu_fill_sync` via `Transfer::copy_after` so every seeded slot
            // is fully written before D2D read. Otherwise publish `gpu_fill_sync`
            // alongside `Copies`'s sync so `Pass(L)` waits on both streams.
            let wait_after = (!seed_copies.is_empty())
                .then(|| opened.gpu_fill_sync.clone())
                .flatten();
            let extra_sync = if all_posted && wait_after.is_none() {
                opened.gpu_fill_sync.take()
            } else {
                None
            };
            let prefill_batch = crate::experts::copies::PrefillBatch {
                layer,
                sequence,
                window,
                generation: pass_key.generation,
                publish_sync: all_posted,
                wait_after,
                extra_sync,
            };
            match copier.copies.post_prefill(items, prefill_batch) {
                Ok(ticket) => {
                    // Always track the ticket on the generation (even when
                    // `held_records` is empty, e.g. seed-only D2D batches
                    // reading scratch) so the generation cannot retire until
                    // `Copies` finishes reading/writing its scratch slots.
                    self.ring.record_copy_batch(pass_key.generation, ticket, held_records);
                    if all_posted {
                        opened.unpublished_copies.clear();
                        self.ring.mark_published(pass_key.generation);
                    } else {
                        opened.unpublished_copies.push(ticket);
                    }
                }
                Err(error) => {
                    // Unhold only THIS unposted batch's source pins (never
                    // handed to `Copies`); if earlier partial batches were
                    // already posted for this generation, quarantine it!
                    for (l, rec) in held_records {
                        core.directory.unhold_tier(core.stack(l), rec);
                    }
                    opened.ring_slots = None;
                    if self.ring.has_posted_copies(pass_key.generation) {
                        self.ring.quarantine(pass_key.generation);
                    } else {
                        if place + 1 == set.end {
                            self.ring.finish_producer(pass_key.generation);
                        }
                        if !self.ring.has_published(pass_key.generation) {
                            self.ring.close_readers(pass_key.generation);
                        }
                        self.flush_pending_window_resets(core);
                    }
                    fail(core, shared, sequence, format!("prefill async DMA post failed: {error}"));
                    return AsyncServe::Done;
                }
            }
        }

        if !all_posted {
            return AsyncServe::Waiting(true);
        }

        if place + 1 == set.end {
            self.ring.finish_producer(pass_key.generation);
            self.flush_pending_window_resets(core);
        }

        // 7. Record telemetry and answer `SCRATCH_ASK` on `ScratchTable`.
        let expert_bytes = core.layers[layer].expert_bytes();
        let count = opened.cold.len() as u64;
        let parked = arrived.elapsed();
        let served = RequestCost {
            misses: count,
            hosted: count,
            bytes: count * expert_bytes,
            parked,
            ..RequestCost::default()
        };
        shared.telemetry.serve(layer, sequence, served);
        let tier = &self.tiers[index];
        let took = GroupLayer {
            union: tier.group_routes.iter().filter(|route| route.is_some()).count() as u64,
            hits: opened.hits.len() as u64,
            pulled: count,
            seeded,
            parked,
            ..GroupLayer::default()
        };
        shared.telemetry.group(point, last, took);
        let last_window = window + 1 == core.extents.windows;
        shared.telemetry.served_whole(Some((point, Instant::now(), last_window)));
        if last_window {
            self.mark(shared, layer, Mark::Served(sequence));
        }
        if window == 0 {
            let table = &core.layers[layer].scratch;
            table.store(sequence, constants::SCRATCH_ASK, constants::SCRATCH_STAGED, 0);
            table.answer(sequence, constants::SCRATCH_ASK, false);
        }
        AsyncServe::Done
    }

    /// Whether no cold expert of the request a read ahead lands into the
    /// host tier (a hint's or the cover's, promoted to demand) is still
    /// landing: the fill copies each from the tier once it lands, never read
    /// again, and the rounds, fixed next, wait for it first. Each still
    /// landing is hastened; its landing's end is an event. On the one store
    /// no landing serves a request ([`copies_from_tier`]): nothing waits for one.
    fn await_landings(
        &mut self,
        layer: usize,
        cold: &[usize],
        core: &mut Core,
        prefetch: &mut Prefetch,
        ledger: &mut crate::experts::interest::Ledger,
        shared: &Shared,
    ) -> bool {
        let stack = core.stack(layer);
        let landing = |scratch: &Self, core: &Core| {
            cold.iter()
                .filter(|&&expert| {
                    copies_from_tier(core) && scratch.conveyor.state(layer, expert).is_none() && core.directory.lands(stack, expert)
                })
                .map(|&expert| (stack, expert))
                .collect::<Vec<_>>()
        };
        let awaited = landing(self, core);
        if awaited.is_empty() {
            return true;
        }
        for &staged in &awaited {
            prefetch.hasten(staged);
        }
        let _ = prefetch.settle(&mut core.directory, ledger, shared);
        self.settle_landings(core);
        landing(self, core).is_empty()
    }

    /// Fix the rounds of the request `at`, opened: the cold experts read
    /// from the file, a round's records at a time, those the conveyor holds
    /// first (whole, then being read, not yet read), so the device converts them while the rest arrive; the plan's
    /// rounds deliver every expert (`ExpertBankPlan::rounds`). Their count,
    /// written before round 0 is answered, is what the device's grids give
    /// the rounds (`routed_scratch_grids`): the rounds past the last with
    /// records neither park nor convert, and are not served; round 0 parks
    /// always. The cold experts are final here: a hit the layer before's
    /// seeding demoted was before this request's round 0 arrived. Those the
    /// host tier keeps whole the tier copy reads, which round 0's answer
    /// lists (the tier list, written before it).
    fn fix_rounds(&mut self, at: At, set_index: usize, window: u64, opened: Opened, core: &mut Core, shared: &Shared) -> Rounds {
        let Point { group, layer, sequence, .. } = at.point;
        let Opened { routed, hits, cold, .. } = opened;
        self.convey(core, shared);
        let round_records = core.extents.round_records;
        let lw = core.layers[layer].layer_window;
        let index = self.tiers.iter().position(|tier| (tier.group, tier.layer) == (group, layer)).expect("a served request's tier");
        // Every cold expert's scratch slot in this window (`scratch_slot` when
        // compact partial leasing is active, else `expert % lw`), given while
        // it awaited them, which the pass reads once its rounds are past.
        let scratch = |tier: &Tier, expert: usize| {
            assert!(tier.sets[set_index].experts[expert].has_scratch(), "a fixed request's cold experts hold scratch slots");
            tier.sets[set_index].experts[expert].scratch_slot(expert, lw)
        };
        // Every expert the request routes in this window is read in place: a
        // hit in the record the map holds for its pass, or a cold one in its
        // window's scratch slot. One with neither would read a slot no round
        // filled: an invariant violation, which ends serving.
        let lease = Lease {
            lender: self.conveyor.lending().group,
            records: self.lease_records.as_deref(),
        };
        let tier = &self.tiers[index];
        for &expert in &routed {
            if expert / lw == window as usize {
                assert!(
                    tier.sets[set_index].experts[expert].has_scratch() || hit(core, layer, expert, sequence, lease).is_some(),
                    "step {sequence} routes expert {expert} at layer {layer} window {window} with neither a held record nor a scratch slot"
                );
            }
        }
        // Those the host tier keeps whole, each its tier record held until
        // the device is past the group, which the tier copy after round 0
        // reads into its scratch slot; the rest the rounds convert, every one
        // on the one store ([`copies_from_tier`]). One whose slot carries a
        // borrower's stored bytes is converted by a round, which
        // `compose_rounds` puts after the borrower's (or `Self::reclaim_slots`
        // holds), as the copy would overwrite them.
        let scratch_group = self.conveyor.serving.expect("a scratch request's group is served").group;
        let last = scratch_group.last();
        let mut tiered = Vec::new();
        let mut listed = Vec::new();
        let stack = core.stack(layer);
        let mut cold = cold
            .into_iter()
            .filter(|&expert| {
                let copied = copies_from_tier(core)
                    && self.conveyor.state(layer, expert).is_none()
                    && self.conveyor.borrower(scratch(&self.tiers[index], expert)).is_none();
                let record = copied.then(|| core.directory.hold_for_pass(stack, expert, last)).flatten();
                if let Some(record) = record {
                    tiered.push(expert);
                    listed.push((record.0 as i32, scratch(&self.tiers[index], expert) as i32));
                    self.held.push((layer, record));
                }
                record.is_none()
            })
            .collect::<Vec<_>>();
        cold.sort_by_cached_key(|&expert| {
            (
                readiness(self.conveyor.state(layer, expert)),
                self.tiers[index].pe_weight_bits(expert),
            )
        });
        let borrowers = cold
            .iter()
            .map(|&expert| match self.conveyor.borrower(scratch(&self.tiers[index], expert)) {
                Some((of, other)) if of == layer && cold.contains(&other) => Some(other),
                _ => None,
            })
            .collect::<Vec<_>>();
        let cold = compose_rounds(&cold, &borrowers, round_records);
        let rounds = cold.len().div_ceil(round_records) as u64;
        // The group's last step seeds where the device reads (its bank group
        // beside a host tier, the one store on unified memory) with what the
        // group routed here, the most reused of it and of what is held
        // (`Directory::seed`), each routed expert ranked beside the last
        // step that routed it: decided once at window 0, then copied and
        // committed per window while each window's slots hold its experts.
        let mut seeded = 0;
        let mut seed_pairs: Vec<(i32, i32)> = Vec::new();
        if sequence == last {
            if window == 0 {
                // Phase-aware bulk conveyor extension release: on unified
                // memory (`Placer::Bank`), when seeding a lender-group layer,
                // evict unowned proactive holds on `[seeded_from, host_lent)`
                // and release every idle (zero active CPU/I/O/GPU reader)
                // extension record from `Host::Claimed` -> `Host::Ready`
                // before `seed_with` chooses destinations. Unused `Host::Ready`
                // extension records are reclaimed immediately after `seed_with`
                // while seeded (`Host::Seeding` / `Host::Kept`) records stay
                // permanently protected from the conveyor (`lent_claimed == false`).
                let lender = self.conveyor.lending().group;
                let host_lent = core.directory.host_lent(lender) as usize;
                let seeded_from = core.directory.seeded_from(lender);
                let has_extension = core.extents.placer == crate::planning::Placer::Bank
                    && core.layers[layer].group == lender
                    && seeded_from < host_lent;
                if has_extension {
                    let evicted_proactive = self.conveyor.evict_unowned_held_in_lent_range(
                        seeded_from..host_lent,
                        |l, e| {
                            self.tiers
                                .iter()
                                .any(|t| t.layer == l && t.sets.iter().any(|s| s.experts[e].is_cold()))
                        },
                    );
                    for key in evicted_proactive {
                        if self.proactive_live.remove(&key) {
                            self.proactive_evicted += 1;
                            self.proactive_evicted_keys.insert(key);
                        }
                    }
                    let releasable: Vec<u32> = (seeded_from..host_lent)
                        .filter(|&r| {
                            core.directory.lent_claimed(lender, HostRecord(r as u32))
                                && !self.conveyor.lent_record_in_use(r)
                        })
                        .map(|r| r as u32)
                        .collect();
                    let busy_ext = (seeded_from..host_lent)
                        .filter(|&r| {
                            core.directory.lent_claimed(lender, HostRecord(r as u32))
                                && self.conveyor.lent_record_in_use(r)
                        })
                        .count();
                    core.directory.release_extension_records(lender, &releasable);
                    tracing::debug!(
                        layer,
                        seeded_from,
                        host_lent,
                        released = releasable.len(),
                        busy = busy_ext,
                        "released idle bulk-extension records for lender-group seeding"
                    );
                }
                let tier = &self.tiers[index];
                let tier_routed = tier.pe_routed();
                let read = tier_routed.iter().map(|&(expert, ..)| expert).collect::<Vec<_>>();
                let set_experts = &tier.sets[set_index].experts;
                let filled = |expert: usize| set_experts[expert].is_cold() && !set_experts[expert].is_failed();
                // Synchronous fill/compute-queue seeding may evict unpinned
                // `Record::Held` victims, but must still honor live transport
                // reader pins and quarantines (`can_reuse`). When a partial
                // `Placer::Bank` lease left `Host::Kept` residents inside the
                // lent range `0..host_lent`, restrict seeding to
                // `SeedMode::FreeOnly` so earlier layers cannot evict a later
                // layer's resident expert and force mid-group `claim_scratch`
                // to steal a lent record still readable by live group steps.
                let seed_mode = if core.extents.placer == crate::planning::Placer::Bank
                    && self.lease_records.as_ref().is_some_and(|leased| {
                        let lent = core.directory.host_lent(lender);
                        (0..lent).any(|r| {
                            leased.binary_search(&r).is_err()
                                && core.directory.host_kept_at(lender, r).is_some()
                        })
                    })
                {
                    SeedMode::FreeOnly
                } else {
                    SeedMode::AllowEvict
                };
                let (seeds, evicted) = shared.transport.with_slot_reuse(|can_reuse| {
                    core.directory.seed_with(
                        at.point,
                        scratch_group,
                        stack,
                        &tier_routed,
                        &read,
                        filled,
                        seed_mode,
                        |g, slot| can_reuse(DestSlot { group: g, slot }),
                    )
                });
                if has_extension {
                    let ext_seeded = seeds
                        .iter()
                        .filter(|&&(_, rec)| rec.index() >= seeded_from && rec.index() < host_lent)
                        .count();
                    core.directory.reclaim_ready_extension(lender);
                    tracing::info!(
                        layer,
                        seeded_from,
                        host_lent,
                        ext_seeded,
                        total_seeded = seeds.len(),
                        "lender-group prompt-end seeding completed with bulk extension"
                    );
                }
                for (owner_stack, expert) in evicted {
                    for &visit in core.visits_of(owner_stack) {
                        self.demote(visit, expert);
                    }
                }
                self.tiers[index].seeds = Some(seeds);
            }
            let first = core.directory.seeded_from(core.layers[layer].group);
            let tier = &self.tiers[index];
            seed_pairs = tier
                .seeds
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .filter(|&&(expert, _)| {
                    expert / lw == window as usize
                        && tier.sets[set_index].experts[expert].has_scratch()
                        && !tier.sets[set_index].experts[expert].is_failed()
                })
                .map(|&(expert, record)| {
                    let named = record.index().checked_sub(first).expect("a seed takes no lent record the group holds");
                    let slot = tier.sets[set_index].experts[expert].scratch_slot(expert, lw);
                    (slot as i32, i32::try_from(named).expect("bank records fit i32"))
                })
                .collect::<Vec<_>>();
            let bounds = ListBounds { from: lw as u64, to: core.layers[layer].lists.bank - first as u64, lent: 0 };
            core.layers[layer].seeds.publish_list(sequence, &seed_pairs, bounds);
            seeded = seed_pairs.len() as u64;
        }
        // The rounds fix the device's order of the request's experts: a
        // record goes to a later round's only while every earlier one's
        // experts have theirs (`convey`).
        for (round, chunk) in (0..).zip(cold.chunks(round_records)) {
            for &expert in chunk {
                self.tiers[index].sets[set_index].schedule_round(layer, expert, round);
            }
        }
        // The tier list, which the tier copy reads after round 0's answer, and
        // which `ExpertTransport` receives directly on the host for producer-
        // enqueued prefill DMA (zero `cuEventSynchronize` drains).
        for &expert in &tiered {
            self.tiers[index].sets[set_index].mark_tiered(layer, expert);
        }
        let tier = ListBounds { from: core.layers[layer].lists.tier, to: lw as u64, lent: 0 };
        core.layers[layer].tiered.publish_list(sequence, &listed, tier);
        shared.transport.publish_prefill_plan(
            layer,
            sequence,
            window,
            crate::experts::transport::PrefillPlan {
                listed,
                seeds: seed_pairs,
            },
        );
        // The window's staged count in its first round lane, which
        // `routed_scratch_grids` reads after round 0's answer, and at window 0
        // the request lane's answer.
        let table = &core.layers[layer].scratch;
        let base_lane = constants::ROUND_LANE(window * core.extents.window_rounds);
        table.store(sequence, base_lane, constants::SCRATCH_STAGED, cold.len() as i32);
        if window == 0 {
            table.store(sequence, constants::SCRATCH_ASK, constants::SCRATCH_STAGED, cold.len() as i32);
            table.answer(sequence, constants::SCRATCH_ASK, false);
        }
        Rounds {
            hits,
            cold,
            tiered,
            rounds,
            round: 0,
            appended: Vec::new(),
            waited: Instant::now(),
            served: RequestCost::default(),
            took: GroupLayer::default(),
            seeded,
            failure: None,
        }
    }

    /// Serve `rounds` as far as their experts allow: each expert of a
    /// round, once held whole in its conveyor record, is appended to the
    /// round's landing list, in landing order, which its round's launch
    /// (`routed_round`) converts as the head counts it, and the round, but
    /// for the last, is answered after its last entry (the last is answered
    /// once the request is counted: its answer releases the device to
    /// complete the step). A round's records free once the device arrives
    /// at a round ordered after its converts. Whether the rounds are over:
    /// every one served, or the request failed (an expert's read failed, or
    /// its step ended without the device arriving, a device error).
    #[allow(clippy::too_many_arguments)]
    fn round(
        &mut self,
        at: At,
        place: usize,
        set_index: usize,
        window: u64,
        set: &std::ops::Range<usize>,
        next_set_start: Option<usize>,
        rounds: &mut Rounds,
        core: &mut Core,
        prefetch: &mut Prefetch,
        ledger: &mut crate::experts::interest::Ledger,
        shared: &Shared,
    ) -> bool {
        let Point { group, layer, sequence, .. } = at.point;
        let round_records = core.extents.round_records;
        let lw = core.layers[layer].layer_window;
        let window_rounds = core.extents.window_rounds;
        let base = window * window_rounds;
        let table = core.layers[layer].scratch.clone();
        let last_round = rounds.rounds.max(1) - 1;
        // The bytes one expert of the layer reads.
        let expert_bytes = core.layers[layer].expert_bytes();
        while rounds.failure.is_none() && rounds.round < rounds.rounds {
            let round = rounds.round;
            let chunk = rounds.cold.chunks(round_records).nth(round as usize).unwrap_or_default().to_vec();
            // Reads into staging that ended free their records, as the
            // rounds the device has converted free theirs (`convey`).
            let _ = prefetch.settle(&mut core.directory, ledger, shared);
            self.convey(core, shared);
            let tier_index = self.tiers.iter().position(|tier| (tier.group, tier.layer) == (group, layer)).expect("a served request's tier");
            let tier = &self.tiers[tier_index];
            if let Some(reason) = chunk.iter().find_map(|&expert| tier.sets[set_index].experts[expert].failure()) {
                rounds.failure = Some(reason.to_owned());
                break;
            }
            assert!(
                chunk.iter().all(|&expert| tier.sets[set_index].experts[expert].has_scratch()),
                "a listed expert holds its scratch slot"
            );
            // A slot carrying a borrower's stored bytes is reclaimed before
            // the round's first entry, which may convert into it; once one
            // is appended, its borrowers are listed, at an earlier round.
            if rounds.appended.is_empty() {
                let slots: Vec<usize> = chunk
                    .iter()
                    .map(|&expert| tier.sets[set_index].experts[expert].scratch_slot(expert, lw))
                    .collect();
                let (free, yielded) = self.reclaim_slots(&slots);
                if yielded {
                    self.convey(core, shared);
                }
                if !free {
                    return self.unfinished(at, rounds, &chunk, shared);
                }
            }
            for &expert in &chunk {
                if rounds.appended.contains(&expert) || !self.conveyor.whole(layer, expert) {
                    continue;
                }
                let record = self.conveyor.list(layer, expert);
                let from = self.conveyor.listed_from(record);
                let slot = self.tiers[tier_index].sets[set_index].experts[expert].scratch_slot(expert, lw);
                core.layers[layer].rounds[(base + round) as usize]
                    .append(sequence, from, slot as i32)
                    .expect("a round's landing list lists no later step while the step's rounds are served");
                rounds.appended.push(expert);
                // Its record frees once the device arrives at the round after
                // in this window, or at the next fill's round 0 at this layer
                // (a followed sibling's, the next window's, or the next pass
                // set's).
                let mut after = Vec::with_capacity(2);
                if round + 1 < window_rounds {
                    after.push((sequence, constants::ROUND_LANE(base + round + 1)));
                }
                if round + 1 == rounds.rounds {
                    if place + 1 < set.end {
                        after.push((group + (place + 1) as u64, constants::ROUND_LANE(base)));
                    } else if window + 1 < core.extents.windows {
                        after.push((group + set.start as u64, constants::ROUND_LANE((window + 1) * window_rounds)));
                    } else if let Some(next_start) = next_set_start {
                        after.push((group + next_start as u64, constants::ROUND_LANE(0)));
                    }
                }
                core.taken.push(Taken {
                    records: vec![Listed { layer, expert }],
                    until: at.point,
                    after,
                });
            }
            if rounds.appended.len() < chunk.len() {
                return self.unfinished(at, rounds, &chunk, shared);
            }
            rounds.served.read += rounds.waited.elapsed();
            rounds.served.misses += chunk.len() as u64;
            // A prompt group's experts are its own reads, none a hint's.
            rounds.served.anticipated[Anticipation::Demand as usize] += chunk.len() as u64;
            rounds.served.bytes += chunk.len() as u64 * expert_bytes;
            rounds.took.conveyed += chunk.len() as u64;
            if round != last_round {
                table.answer(sequence, constants::ROUND_LANE(base + round), false);
                shared.parks.settle();
            }
            rounds.round += 1;
            rounds.appended.clear();
            rounds.waited = Instant::now();
        }
        true
    }

    /// Round `rounds.round` waits for experts of `chunk` still reading (or
    /// for the slots they convert into): not over, unless its step ended
    /// without the device arriving (a device error), which leaves nothing
    /// to arrive and fails the request.
    fn unfinished(&self, at: At, rounds: &mut Rounds, chunk: &[usize], shared: &Shared) -> bool {
        let Point { layer, sequence, .. } = at.point;
        if !shared.steps.ended(sequence) {
            return false;
        }
        rounds.served.read += rounds.waited.elapsed();
        rounds.failure = Some(format!(
            "step {sequence} ended before scratch round {} of layer {layer}: the step ended, the round waiting for experts {chunk:?}",
            rounds.round
        ));
        true
    }

    /// The rounds of the request window `at` its point from chain place
    /// `place`, arrived at `arrived`, of tier `index`, are over: count it,
    /// publish its window entries, and answer its last round, or fail it.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &mut self,
        at: At,
        place: usize,
        set_index: usize,
        window: u64,
        arrived: Instant,
        index: usize,
        rounds: Rounds,
        core: &mut Core,
        shared: &Shared,
    ) {
        let point = at.point;
        let Point { layer, sequence, .. } = point;
        let Rounds { hits, cold, tiered, rounds, mut served, mut took, seeded, failure, .. } = rounds;
        let lw = core.layers[layer].layer_window;
        let window_rounds = core.extents.window_rounds;
        let base = window * window_rounds;
        let last_window = window + 1 == core.extents.windows;
        let last_round = rounds.max(1) - 1;
        let expert_bytes = core.layers[layer].expert_bytes();
        // The misses the fill copies from the host tier, served as a decode
        // request's tier misses are counted: none is read.
        if failure.is_none() {
            served.misses += tiered.len() as u64;
            served.hosted += tiered.len() as u64;
            served.bytes += tiered.len() as u64 * expert_bytes;
            took.pulled += tiered.len() as u64;
        }
        served.parked = arrived.elapsed();
        took.parked = served.parked;
        shared.telemetry.serve(layer, sequence, served);
        let last = self.conveyor.serving.expect("a scratch request's group is served").group.last();
        let tier = &mut self.tiers[index];
        took.union = tier.group_routes.iter().filter(|route| route.is_some()).count() as u64;
        took.hits = hits.len() as u64;
        took.seeded = seeded;
        shared.telemetry.group(point, last, took);
        match failure {
            // The device's time after a failed step is no layer's compute.
            Some(reason) => {
                let remaining = self.tiers[index]
                    .places[place]
                    .take()
                    .map(|request| request.cold.into_iter().filter(|&expert| expert / lw > window as usize).collect::<Vec<_>>())
                    .unwrap_or_default();
                let forfeited = hits
                    .iter()
                    .map(|&(expert, _)| expert)
                    .chain(cold)
                    .chain(tiered)
                    .chain(remaining);
                self.forfeit(index, set_index, place, forfeited, core);
                shared.telemetry.served_whole(None);
                fail(core, shared, sequence, reason);
            }
            None => {
                self.tiers[index].served_windows += 1;
                if window == 0 {
                    for &(expert, _) in &hits {
                        core.layers[layer].windows[0].store(expert, -2);
                    }
                }
                for &expert in cold.iter().chain(&tiered) {
                    let slot = self.tiers[index].sets[set_index].experts[expert].scratch_slot(expert, lw);
                    core.layers[layer].windows[window as usize].store(expert, slot as i32);
                }
                shared.telemetry.served_whole(Some((point, Instant::now(), last_window)));
                if last_window {
                    self.mark(shared, layer, Mark::Served(sequence));
                }
                // The rounds past the last with records in this window are
                // answered before it (its answer releases the device to run
                // the pass or seed commit).
                let table = &core.layers[layer].scratch;
                for round in (last_round..window_rounds).rev() {
                    table.answer(sequence, constants::ROUND_LANE(base + round), false);
                    shared.parks.settle();
                }
            }
        }
    }

    /// A scratch claim unmapped expert `expert` of `layer`: any request taken
    /// there that counted it a hit, whose rounds have not arrived, reads it
    /// instead.
    fn demote(&mut self, layer: usize, expert: usize) {
        let Some(tier) = self.tiers.iter_mut().find(|tier| tier.layer == layer) else {
            return;
        };
        let open_set = tier.open_set;
        for set_idx in open_set..tier.sets.len() {
            let range = tier.sets[set_idx].range.clone();
            let mut reader = None;
            for request in tier.places[range.clone()].iter_mut().flatten() {
                if let Some(at) = request.hits.iter().position(|&(hit, _)| hit == expert) {
                    request.hits.swap_remove(at);
                    if !request.cold.contains(&expert) {
                        request.cold.push(expert);
                    }
                    reader.get_or_insert(request.sequence);
                }
            }
            if !matches!(tier.sets[set_idx].experts[expert], SetSlot::Hit) {
                continue;
            }
            if let Some(reader) = reader {
                let carried = self.conveyor.state(layer, expert).is_some()
                    && !tier.sets[..set_idx].iter().any(|earlier| earlier.experts[expert].is_cold());
                tier.sets[set_idx].assign(expert, reader, carried);
            } else if set_idx > open_set {
                // First router is no longer in `hits`; assign to the earliest
                // remaining router in this future pass set, or reset to
                // `Unrouted` so later `ingest_place` classifies it as cold.
                let fallback = tier.places[range]
                    .iter_mut()
                    .flatten()
                    .find(|request| request.routed.contains(&expert));
                if let Some(request) = fallback {
                    if !request.cold.contains(&expert) {
                        request.cold.push(expert);
                    }
                    let seq = request.sequence;
                    let carried = self.conveyor.state(layer, expert).is_some()
                        && !tier.sets[..set_idx].iter().any(|earlier| earlier.experts[expert].is_cold());
                    tier.sets[set_idx].assign(expert, seq, carried);
                } else {
                    tier.sets[set_idx].experts[expert] = SetSlot::Unrouted;
                }
            }
            // When `set_idx == open_set` and no pending `request.hits` holds
            // `expert`, leave `SetSlot::Hit` intact so `claim_scratch` on the
            // active/next request of `open_set` adopts and converts it.
        }
    }

    /// The step at chain place `place` in pass set `set_index` failed without
    /// converting `experts`, its request's at tier `index`'s layer, which no
    /// earlier step of that pass set routed there: each is the next later
    /// step's in the pass set that routes it, a hit or read in its rounds
    /// (`PassSet::assign`), and one no later step took is the pass set's no
    /// more (and the tier's no more if no other pass set routes it).
    pub(super) fn forfeit(&mut self, index: usize, set_index: usize, place: usize, experts: impl IntoIterator<Item = usize>, core: &Core) {
        let lease = Lease {
            lender: self.conveyor.lending().group,
            records: self.lease_records.as_deref(),
        };
        let tier = &mut self.tiers[index];
        let layer = tier.layer;
        let end = tier.sets[set_index].range.end.min(tier.places.len());
        for expert in experts {
            let later = (place + 1 < end)
                .then(|| {
                    tier.places[place + 1..end]
                        .iter_mut()
                        .flatten()
                        .find(|later| later.routed.contains(&expert))
                })
                .flatten();
            let held = |later: &Request| hit(core, layer, expert, later.sequence, lease);
            match later.map(|later| (held(later), later)) {
                Some((Some(record), later)) => {
                    later.hits.push((expert, record));
                    tier.sets[set_index].experts[expert] = SetSlot::Hit;
                }
                Some((None, later)) => {
                    let reader = later.sequence;
                    later.cold.push(expert);
                    let carried = self.conveyor.state(layer, expert).is_some()
                        && !tier.sets[..set_index].iter().any(|earlier| earlier.experts[expert].is_cold());
                    tier.sets[set_index].assign(expert, reader, carried);
                }
                None => {
                    tier.sets[set_index].experts[expert] = SetSlot::Unrouted;
                    if !tier.sets.iter().any(|set| !matches!(set.experts[expert], SetSlot::Unrouted)) {
                        tier.group_routes[expert] = None;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        HostRecord, Lease, PassReaderEvent, ReaderId, ScratchRing, compose_rounds, prefill_hit_probability,
    };
    use crate::experts::directory::{Directory, HostTier, Placement};
    use super::super::steps::ScratchGroup;
    use std::collections::HashSet;

    /// A slot's expert converts in a round after its borrower's, which
    /// converts the borrower out of it, the rest in the order they are
    /// ready; where no other expert fills a round, it joins its
    /// borrower's.
    #[test]
    fn a_slots_expert_converts_after_its_borrower() {
        // Expert 3 borrows 1's slot, 5 borrows 0's: 1 and 0 wait a round.
        let cold = [1, 3, 0, 5, 2, 4];
        let borrowers = [Some(3), None, Some(5), None, None, None];
        assert_eq!(compose_rounds(&cold, &borrowers, 2), [3, 5, 1, 0, 2, 4]);
        // One round: the slot's expert joins its borrower's.
        assert_eq!(compose_rounds(&[1, 3], &[Some(3), None], 2), [3, 1]);
        // Another expert fills round 0: 1 waits for round 1.
        assert_eq!(compose_rounds(&[1, 3, 0], &[Some(3), None, None], 2), [3, 0, 1]);
        // Its borrower ready last, in the last full round, which nothing
        // else fills: 1 joins it.
        assert_eq!(compose_rounds(&[2, 4, 3, 1], &[None, None, None, Some(3)], 2), [2, 4, 3, 1]);
    }

    /// Under a demand-derived partial prompt lease (`Some(&[2, 5])` out of
    /// `lent = 12` on lender group 0), unleased resident records in `0..12`
    /// of the lender (and every record of any non-lender group, even when its
    /// index appears in the lender's subset) are valid hits (`!lease.holds`),
    /// while named or claimed records of the lender are rejected; under a full
    /// lease (`None`), every record in `0..12` of the lender is rejected and
    /// records `>= 12` or belonging to another group are allowed.
    #[test]
    fn lease_holds_scopes_partial_claimed_and_full_leases_to_lender_group() {
        let mut directory = Directory::new(
            &[0, 0],
            &[0, 1],
            &[8, 8],
            HostTier {
                records: vec![20, 20],
                lent: vec![12, 0],
                reserve: 0,
                placement: Placement::Replay,
            },
        );
        let subset = [2u32, 5u32];
        let partial = Lease { lender: 0, records: Some(&subset) };

        // Unleased resident records in lender's `0..12` are NOT held.
        assert!(!partial.holds(0, 0, &directory));
        assert!(!partial.holds(0, 11, &directory));
        // Empty partial lease (0 absent experts) allows every record in `0..12`.
        let empty = Lease { lender: 0, records: Some(&[]) };
        assert!(!empty.holds(0, 0, &directory));
        assert!(!empty.holds(0, 11, &directory));
        // Named subset records on lender are held.
        assert!(partial.holds(0, 2, &directory));
        assert!(partial.holds(0, 5, &directory));
        // Non-lender group records are NEVER held, even when their index matches the lender's subset.
        assert!(!partial.holds(1, 0, &directory));
        assert!(!partial.holds(1, 2, &directory));
        assert!(!partial.holds(1, 5, &directory));

        // Claiming record 0 on lender makes `holds(0, 0)` true even under an
        // empty/partial subset that does not name 0, while group 1 remains unheld.
        directory.lease_records(0, ScratchGroup::at(1, 1), Some(&[0]), false, None, |_, _| true);
        assert!(partial.holds(0, 0, &directory));
        assert!(empty.holds(0, 0, &directory));
        assert!(!partial.holds(1, 0, &directory));

        // Full lease (`None`) holds every record in lender's `0..12`, allows
        // `>= 12` on lender, and never holds records of non-lender group 1.
        let full = Lease { lender: 0, records: None };
        assert!(full.holds(0, 0, &directory));
        assert!(full.holds(0, 11, &directory));
        assert!(!full.holds(0, 12, &directory));
        assert!(!full.holds(1, 0, &directory));
        assert!(!full.holds(1, 2, &directory));
        assert!(!full.holds(1, 11, &directory));

        // With a bulk extension `[seeded_from = 8, lent = 12)`, extension records
        // are held iff `directory.lent_claimed` is true — even when named by a
        // partial subset or full lease.
        directory.set_host_seeded_from(0, 8);
        let ext_subset = [2u32, 9u32, 10u32];
        let ext_partial = Lease { lender: 0, records: Some(&ext_subset) };
        // Before claiming extension records 9 and 10, neither partial nor full holds them.
        assert!(!ext_partial.holds(0, 9, &directory));
        assert!(!ext_partial.holds(0, 10, &directory));
        assert!(!full.holds(0, 9, &directory));
        assert!(!full.holds(0, 10, &directory));
        // Group-start `may_evict = true` (even without a `copy` closure) claims extension records.
        directory.lease_records(0, ScratchGroup::at(1, 2), Some(&ext_subset), true, None, |_, _| true);
        assert!(directory.lent_claimed(0, HostRecord(9)));
        assert!(directory.lent_claimed(0, HostRecord(10)));
        assert!(ext_partial.holds(0, 9, &directory));
        assert!(full.holds(0, 9, &directory));
        // Releasing extension record 9 drops it from `holds` immediately.
        directory.release_extension_records(0, &[9]);
        assert!(!directory.lent_claimed(0, HostRecord(9)));
        assert!(!ext_partial.holds(0, 9, &directory));
        assert!(!full.holds(0, 9, &directory));
        assert!(ext_partial.holds(0, 10, &directory));
    }

    /// `ScratchRing` wraps around `0..capacity` without aliasing any in-flight
    /// generation, enforces backpressure when full, releases multi-chunk pass
    /// sets together, handles out-of-order releases safely, and resets on form
    /// change.
    #[test]
    fn scratch_ring_wrap_around_release_and_non_aliasing() {
        let mut ring = ScratchRing::default();
        let form = [0usize, 1, 2];
        let p0 = ring.begin_or_get_generation(1, 0, 0, 0);
        let p1 = ring.begin_or_get_generation(1, 1, 0, 0);

        let r0 = ReaderId(10);
        let r1 = ReaderId(11);
        let r2 = ReaderId(12);
        let r3 = ReaderId(13);
        let r4 = ReaderId(14);

        // Allocate 6 and 6 out of capacity 16 -> 12 used, 4 free.
        let s0 = ring.alloc(p0, &form, 16, 6);
        assert_eq!(s0, vec![0, 1, 2, 3, 4, 5]);
        ring.finish_producer(p0.generation);
        assert!(ring.register_reader(p0.generation, r0));
        assert!(!ring.close_readers(p0.generation));

        let s1 = ring.alloc(p1, &form, 16, 6);
        assert_eq!(s1, vec![6, 7, 8, 9, 10, 11]);
        ring.finish_producer(p1.generation);
        assert!(ring.register_reader(p1.generation, r1));
        assert!(!ring.close_readers(p1.generation));
        assert!(!ring.can_alloc(&form, 16, 8), "only 4 slots free");

        // Retire p0 -> 6..12 still occupied, 10 slots free -> allocate 8 wrapping around!
        assert!(ring.retire_reader(p0.generation, r0));
        assert!(ring.can_alloc(&form, 16, 8));
        let p2 = ring.begin_or_get_generation(1, 2, 0, 0);
        let s2 = ring.alloc(p2, &form, 16, 8);
        assert_eq!(s2, vec![12, 13, 14, 15, 0, 1, 2, 3]);
        ring.finish_producer(p2.generation);
        assert!(ring.register_reader(p2.generation, r2));
        assert!(!ring.close_readers(p2.generation));

        // Verify zero aliasing between s1 (in flight) and s2 (wrapped around).
        let live_s1: HashSet<usize> = s1.iter().copied().collect();
        for slot in &s2 {
            assert!(!live_s1.contains(slot), "wrapped slot {slot} aliased in-flight pass p1");
        }

        // Out-of-order retirement of p2 retires its generation, but must NOT
        // advance `head` past unreleased p1.
        assert!(ring.retire_reader(p2.generation, r2));
        assert!(!ring.has_live_layer(2));
        assert!(!ring.can_alloc(&form, 16, 6), "slots remain pinned until p1 releases");

        // Retiring p1 drains both p1 and already-released p2 -> ring empty.
        assert!(ring.retire_reader(p1.generation, r1));
        assert!(ring.can_alloc(&form, 16, 16));

        // Multi-chunk pass set sharing one generation p3: both leases released together.
        let p3 = ring.begin_or_get_generation(1, 3, 0, 0);
        assert_eq!(ring.begin_or_get_generation(1, 3, 0, 0), p3, "same open pass set reuses generation");
        let s3a = ring.alloc(p3, &form, 16, 5);
        let s3b = ring.alloc(p3, &form, 16, 7);
        assert_eq!(s3a, vec![0, 1, 2, 3, 4]);
        assert_eq!(s3b, vec![5, 6, 7, 8, 9, 10, 11]);
        assert!(ring.has_live_set(3, 0));
        // Different form blocked while used > 0.
        assert!(!ring.can_alloc(&[9, 9, 9], 16, 1));
        ring.finish_producer(p3.generation);
        assert!(ring.register_reader(p3.generation, r3));
        assert!(!ring.close_readers(p3.generation));
        assert!(ring.retire_reader(p3.generation, r3));
        assert!(!ring.has_live_set(3, 0));
        assert!(ring.can_alloc(&[9, 9, 9], 8, 8));

        // Zero-slot pass still tracks `has_live_set` and `has_live_layer` without
        // blocking form/capacity until its GPU reader retires.
        let p4 = ring.begin_or_get_generation(1, 4, 0, 0);
        assert!(ring.alloc(p4, &form, 16, 0).is_empty());
        ring.finish_producer(p4.generation);
        assert!(ring.register_reader(p4.generation, r4));
        assert!(!ring.close_readers(p4.generation));
        assert!(ring.has_live_set(4, 0));
        assert!(ring.has_live_layer(4));
        assert!(ring.can_alloc(&[9, 9, 9], 8, 8));
        assert!(ring.retire_reader(p4.generation, r4));
        assert!(!ring.has_live_set(4, 0));
        assert!(!ring.has_live_layer(4));
    }

    /// Delay prior set's reader, publish next set reusing the exact same
    /// `(layer, set_start, window)` under a new generation, cancel/retire,
    /// then deliver stale & duplicate completions -> verify old generation
    /// NEVER releases the new generation's slot or `WindowTable`, and
    /// retirement happens strictly once.
    #[test]
    fn scratch_ring_stale_generation_and_duplicate_callback_never_release_new_slot() {
        let mut ring = ScratchRing::default();
        let form = [1usize; 3];

        // Generation 1 at (group=1, layer=0, set_start=0, window=0): delayed reader r1.
        let gen1 = ring.begin_or_get_generation(1, 0, 0, 0);
        let slots1 = ring.alloc(gen1, &form, 8, 4);
        assert_eq!(slots1, vec![0, 1, 2, 3]);
        ring.finish_producer(gen1.generation);
        let r1 = ReaderId(1);
        assert!(ring.register_reader(gen1.generation, r1));
        assert!(!ring.close_readers(gen1.generation));

        // Generation 2 at the EXACT SAME (layer=0, set_start=0, window=0) in a
        // new group (or after cancel/reuse) gets a distinct monotonic ScratchGenId.
        let gen2 = ring.begin_or_get_generation(2, 0, 0, 0);
        assert_ne!(gen1.generation, gen2.generation);
        let slots2 = ring.alloc(gen2, &form, 8, 4);
        assert_eq!(slots2, vec![4, 5, 6, 7]);
        ring.finish_producer(gen2.generation);
        let r2 = ReaderId(2);
        assert!(ring.register_reader(gen2.generation, r2));
        assert!(!ring.close_readers(gen2.generation));

        // Retire gen1 cleanly.
        assert!(ring.apply_reader_event(PassReaderEvent::Retired { key: gen1, reader: r1 }));
        assert_eq!(ring.used, 4, "only gen1's 4 slots freed; gen2's 4 slots stay pinned");
        assert!(ring.has_live_set(0, 0), "gen2 still keeps (layer=0, set_start=0) live");
        assert!(ring.has_live_layer(0), "gen2 still keeps layer 0 WindowTable live");

        // Deliver a stale/duplicate completion for gen1 (both with r1 and even
        // with r2!) -> MUST be a complete no-op and NEVER release gen2!
        assert!(!ring.apply_reader_event(PassReaderEvent::Retired { key: gen1, reader: r1 }));
        assert!(!ring.apply_reader_event(PassReaderEvent::Retired { key: gen1, reader: r2 }));
        assert!(!ring.apply_reader_event(PassReaderEvent::Closed { key: gen1 }));
        assert_eq!(ring.used, 4, "stale gen1 callbacks must never touch gen2");
        assert!(ring.has_live_set(0, 0));

        // Retire gen2 strictly once; second duplicate callback is a no-op.
        assert!(ring.apply_reader_event(PassReaderEvent::Retired { key: gen2, reader: r2 }));
        assert_eq!(ring.used, 0);
        assert!(!ring.has_live_set(0, 0));
        assert!(!ring.has_live_layer(0));
        assert!(!ring.apply_reader_event(PassReaderEvent::Retired { key: gen2, reader: r2 }));
    }

    /// Zero readers (cancel before submit): closing reader admission before
    /// any reader registers retires the generation cleanly ONLY once the
    /// producer has also stopped writing and all copies completed.
    #[test]
    fn scratch_ring_zero_readers_cancel_before_submit_retires_once_producer_stops() {
        let mut ring = ScratchRing::default();
        let form = [1usize; 3];
        let gen = ring.begin_or_get_generation(1, 0, 0, 0);
        let _slots = ring.alloc(gen, &form, 8, 3);
        ring.record_copy_batch(gen.generation, 42, vec![(0, HostRecord(7))]);

        // Cancel before GPU submit (0 readers): closes reader admission, but
        // producer is still open AND copy ticket 42 is still in flight.
        assert!(!ring.apply_reader_event(PassReaderEvent::Closed { key: gen }));
        assert!(ring.has_live_layer(0));
        assert_eq!(ring.used, 3);

        // Producer stops, but copy ticket 42 is still in flight -> still live!
        assert!(!ring.finish_producer(gen.generation));
        assert!(ring.has_live_layer(0));
        assert_eq!(ring.used, 3);

        // Copy ticket 42 completes -> source pin returned AND generation retires!
        let (released, err, progressed) = ring.settle_copies(|t| Ok(t == 42));
        assert!(err.is_none());
        assert!(progressed);
        assert_eq!(released, vec![(0, HostRecord(7))]);
        assert!(!ring.has_live_layer(0));
        assert_eq!(ring.used, 0);
    }

    /// Multiple `Pass`es reading the same generation: generation retires ONLY
    /// once reader admission is closed AND EVERY registered reader retires;
    /// closing admission rejects any subsequent reader registration.
    #[test]
    fn scratch_ring_multiple_readers_and_closed_admission_rejects_late_reader() {
        let mut ring = ScratchRing::default();
        let form = [1usize; 3];
        let gen = ring.begin_or_get_generation(1, 2, 0, 0);
        let _slots = ring.alloc(gen, &form, 8, 4);
        ring.finish_producer(gen.generation);

        let r1 = ReaderId(1);
        let r2 = ReaderId(2);
        let r_late = ReaderId(3);
        assert!(ring.register_reader(gen.generation, r1));
        assert!(ring.register_reader(gen.generation, r2));

        // Even if r1 retires before admission closes, generation stays live.
        assert!(!ring.retire_reader(gen.generation, r1));
        assert!(ring.has_live_layer(2));

        // Close reader admission BEFORE checking last reader -> late reader
        // registration is rejected, and r2 still pins the generation.
        assert!(!ring.close_readers(gen.generation));
        assert!(!ring.register_reader(gen.generation, r_late), "closed admission rejects new readers");
        assert!(ring.has_live_layer(2));
        assert_eq!(ring.used, 4);

        // Retiring last reader r2 retires the generation exactly once.
        assert!(ring.retire_reader(gen.generation, r2));
        assert!(!ring.has_live_layer(2));
        assert_eq!(ring.used, 0);
    }

    /// Seed-only D2D copy batch (0 `HostRecord`s, reading scratch on `Copies`):
    /// even if all GPU `Pass` readers have already retired, the generation MUST
    /// stay live until the seed-copy `Copies` ticket completes.
    #[test]
    fn scratch_ring_seed_only_copy_batch_blocks_retirement_until_copies_complete() {
        let mut ring = ScratchRing::default();
        let form = [1usize; 3];
        let gen = ring.begin_or_get_generation(1, 0, 0, 0);
        let _slots = ring.alloc(gen, &form, 8, 2);
        // Seed-only batch: empty HostRecord pin list, reading ScratchRing -> Bank.
        ring.record_copy_batch(gen.generation, 99, Vec::new());
        ring.finish_producer(gen.generation);

        let r1 = ReaderId(1);
        assert!(ring.register_reader(gen.generation, r1));
        assert!(!ring.close_readers(gen.generation));
        // GPU Pass reader finishes first, but seed copy ticket 99 is still in flight!
        assert!(!ring.retire_reader(gen.generation, r1));
        assert!(ring.has_live_layer(0));
        assert_eq!(ring.used, 2);

        // Once seed copy ticket 99 completes on Copies, generation retires!
        let (released, err, progressed) = ring.settle_copies(|t| Ok(t == 99));
        assert!(released.is_empty());
        assert!(err.is_none());
        assert!(progressed);
        assert!(!ring.has_live_layer(0));
        assert_eq!(ring.used, 0);
    }

    /// Queue-wide copy fault and post-submit GPU registration/wait fault BOTH
    /// quarantine the generation so its `ScratchRing` slots, `WindowTable`, and
    /// `HostRecord` source pins are NEVER prematurely freed.
    #[test]
    fn scratch_ring_queue_fault_and_registration_fault_quarantine_slots_and_pins() {
        let mut ring = ScratchRing::default();
        let form = [1usize; 3];

        // Case 1: Queue-wide fault on an in-flight `Copies` batch.
        let gen_copy_fault = ring.begin_or_get_generation(1, 0, 0, 0);
        let _s0 = ring.alloc(gen_copy_fault, &form, 8, 3);
        ring.record_copy_batch(gen_copy_fault.generation, 7, vec![(0, HostRecord(11))]);
        ring.finish_producer(gen_copy_fault.generation);
        let r0 = ReaderId(1);
        assert!(ring.register_reader(gen_copy_fault.generation, r0));
        assert!(!ring.close_readers(gen_copy_fault.generation));

        let (released, err, progressed) = ring.settle_copies(|_| Err("queue fault".into()));
        assert!(released.is_empty(), "faulted batch must NOT unhold HostRecord source pins");
        assert!(err.is_some());
        assert!(progressed);
        assert!(ring.has_quarantined());
        assert!(ring.has_live_layer(0), "quarantined layer WindowTable stays pinned");
        assert_eq!(ring.used, 3, "quarantined ScratchRing slots stay withheld");
        // Even if the GPU reader later reports retired, quarantine is sticky!
        assert!(!ring.retire_reader(gen_copy_fault.generation, r0));
        assert!(ring.has_live_layer(0));
        assert_eq!(ring.used, 3);

        // Case 2: Accepted GPU submission whose completion registration/wait fails.
        let gen_gpu_fault = ring.begin_or_get_generation(1, 1, 0, 0);
        let _s1 = ring.alloc(gen_gpu_fault, &form, 8, 2);
        ring.finish_producer(gen_gpu_fault.generation);
        assert!(!ring.apply_reader_event(PassReaderEvent::Quarantined { key: gen_gpu_fault }));
        assert!(ring.has_quarantined());
        assert!(ring.has_live_layer(1));
        assert_eq!(ring.used, 5, "both quarantined generations stay withheld");
        // Closing group admission on `clear_past` must NOT un-quarantine them,
        // and `has_unretired()` must stay `true` so `clear_past` refuses to
        // clear the serving group or admit another group that would trip
        // `!has_live_layer`.
        assert!(!ring.close_group_admission(1));
        assert!(ring.has_unretired());
        assert!(ring.has_live_layer(0));
        assert!(ring.has_live_layer(1));
        assert_eq!(ring.used, 5);
    }

    /// Regression test (`mt6zgn`): a copy fault discovered during `clear_past`
    /// must be reported through the single error-reporting owner (never
    /// discarded), quarantine the generation, and keep `has_unretired()` true
    /// so `clear_past` cannot clear and admit a subsequent group whose
    /// `publish` asserts `!has_live_layer`.
    #[test]
    fn scratch_ring_clear_past_copy_fault_reports_error_and_blocks_reentry() {
        let mut ring = ScratchRing::default();
        let form = [1usize; 2];
        let gen = ring.begin_or_get_generation(1, 0, 0, 0);
        let _slots = ring.alloc(gen, &form, 4, 2);
        ring.record_copy_batch(gen.generation, 17, vec![(0, HostRecord(3))]);

        // Group ends on the device: close admission, then settle copies.
        assert!(!ring.close_group_admission(1));
        let (released, first_error, progressed) =
            ring.settle_copies(|ticket| {
                assert_eq!(ticket, 17);
                Err("dma queue fault".into())
            });
        assert!(released.is_empty(), "faulted copy must keep HostRecord source pins held");
        assert_eq!(first_error.as_deref(), Some("dma queue fault"));
        assert!(progressed);
        assert!(ring.has_quarantined());
        assert!(
            ring.has_unretired(),
            "quarantined generation must keep has_unretired() true so clear_past refuses to clear"
        );
        assert!(ring.has_live_layer(0));

        // Subsequent polls skip the quarantined generation, so the original
        // error from the first poll was the only opportunity to report it, and
        // `has_unretired()` must STILL block `clear_past` from clearing.
        let (released2, err2, progressed2) = ring.settle_copies(|_| Ok(true));
        assert!(released2.is_empty());
        assert!(err2.is_none());
        assert!(!progressed2);
        assert!(ring.has_unretired());
        assert!(ring.has_live_layer(0));
    }

    /// Regression test (`mgyvnk`, `mfhrn6`):
    /// - `copies_settled` must return `false` for missing, quarantined, and
    ///   retired generations, `false` when any requested ticket is still in
    ///   flight, and `true` for a live generation when only unrelated tickets
    ///   (or none) are in flight.
    /// - `finish_gpu_convert` must keep a live generation pinned while GPU
    ///   converts are pending, retire once drained, and ignore stale retired
    ///   generation IDs without affecting a newer live generation's lease.
    #[test]
    fn scratch_ring_copies_settled_requires_live_generation_and_gpu_convert_lease_safety() {
        let mut ring = ScratchRing::default();
        let form = [1usize; 2];

        // Missing generation is NEVER considered settled.
        assert!(!ring.copies_settled(crate::experts::transport::ScratchGenId(999), &[]));

        let gen1 = ring.begin_or_get_generation(1, 0, 0, 0);
        let _slots = ring.alloc(gen1, &form, 4, 2);
        assert!(ring.copies_settled(gen1.generation, &[]));

        // Active Copies batch blocks only callers holding its ticket (`11`);
        // a sibling step with no unpublished partial copies (`&[]`) or an
        // unrelated ticket (`&[99]`) does not stall on ticket 11.
        ring.record_copy_batch(gen1.generation, 11, vec![(0, HostRecord(1))]);
        assert!(ring.copies_settled(gen1.generation, &[]));
        assert!(ring.copies_settled(gen1.generation, &[99]));
        assert!(!ring.copies_settled(gen1.generation, &[11]));
        let (released, err, progressed) = ring.settle_copies(|t| Ok(t == 11));
        assert_eq!(released, vec![(0, HostRecord(1))]);
        assert!(err.is_none());
        assert!(progressed);
        assert!(ring.copies_settled(gen1.generation, &[]));
        assert!(ring.copies_settled(gen1.generation, &[11]));

        // In-flight GPU convert pins gen1 even after producer + reader close.
        ring.record_gpu_convert(gen1.generation);
        assert!(!ring.finish_producer(gen1.generation));
        assert!(!ring.close_group_admission(1));
        assert!(ring.has_live_layer(0));
        assert!(ring.finish_gpu_convert(gen1.generation), "draining last GPU convert retires gen1");
        assert!(!ring.has_live_layer(0));
        assert!(
            !ring.copies_settled(gen1.generation, &[]),
            "retired generation must not report copies_settled"
        );

        // Allocate a new live gen2 with its own GPU convert lease and an
        // unrelated in-flight copy ticket; a late completion for retired gen1
        // must NOT touch gen2's lease.
        let gen2 = ring.begin_or_get_generation(2, 0, 0, 0);
        let _slots2 = ring.alloc(gen2, &form, 4, 2);
        ring.record_gpu_convert(gen2.generation);
        ring.record_copy_batch(gen2.generation, 22, vec![(0, HostRecord(2))]);
        assert!(!ring.finish_gpu_convert(gen1.generation), "stale gen1 completion is a no-op");
        assert!(ring.is_live(gen2.generation));
        assert!(ring.copies_settled(gen2.generation, &[]));
        assert!(ring.copies_settled(gen2.generation, &[99]));
        assert!(!ring.copies_settled(gen2.generation, &[22]));

        // Quarantined gen2 must NOT report copies_settled even for `&[]` or
        // an unrelated ticket.
        ring.quarantine(gen2.generation);
        assert!(!ring.copies_settled(gen2.generation, &[]));
        assert!(!ring.copies_settled(gen2.generation, &[99]));
    }

    /// Regression test (`mgyvnk`): a duplicate `finish_gpu_convert` on a live
    /// generation with zero pending GPU converts is an invariant violation
    /// (never silently absorbed by `saturating_sub`).
    #[test]
    #[should_panic(expected = "duplicate or unmatched finish_gpu_convert")]
    fn scratch_ring_duplicate_finish_gpu_convert_panics() {
        let mut ring = ScratchRing::default();
        let form = [1usize; 2];
        let gen = ring.begin_or_get_generation(1, 0, 0, 0);
        let _slots = ring.alloc(gen, &form, 4, 2);
        ring.record_gpu_convert(gen.generation);
        assert!(!ring.finish_gpu_convert(gen.generation));
        // Second completion for the same live generation must panic.
        let _ = ring.finish_gpu_convert(gen.generation);
    }

    /// Merged Lane A + Lane B (`Placer::Tier` + proactive `L+1` + GPU convert)
    /// edge test (`ms6xtj`): proactive file work adopted into a `ScratchRing`
    /// generation and handed off to GPU conversion, then cancelled and slot-
    /// reused by a newer generation, must preserve:
    /// 1. Exactly one owner / handoff (`State::Held -> State::Listed`),
    /// 2. No speculative eviction of the pinned generation's conveyor record,
    /// 3. No stale arrival credited after cancel / slot reuse (`!is_live`),
    /// 4. No concurrent host + GPU duplicate conversion (`held_without_landing`
    ///    excludes `State::Listed` and `land_conveyed` is disabled when
    ///    `async_dma && converter.is_some()`).
    #[test]
    fn proactive_tier_adoption_and_gpu_convert_cancel_reuse_preserves_single_owner() {
        use crate::experts::conveyor::{Carrier, Conveyor, Lending, LentPool, State};

        let carrier = Carrier {
            records: 2,
            slots: 0,
            lending: Lending {
                group: 0,
                pools: vec![LentPool { record: 1024, offset: 0, conveyor: 1024 }],
                scratch: Vec::new(),
                seeded_from: None,
            },
            pools: Vec::new(),
        };
        let mut conveyor = Conveyor::new(vec![vec![0], vec![0]], &[4, 4], carrier);
        let mut ring = ScratchRing::default();
        let form = [1usize; 2];

        // 1. Proactive `L+1` file read (layer 1, expert 2) takes record 0 via
        //    atomic reserve admission and settles into `State::Held`.
        let taken = conveyor
            .try_take_proactive_batch(1, &[2], 0, 1, |_, _| true, |_, _| true)
            .expect("fits beyond reserve=1");
        assert_eq!(taken, vec![(2, 0)]);
        conveyor.hold_for_test(1, 2, 0);

        // Adopt proactive (layer 1, expert 2) into live generation `gen1` and
        // hand off ONCE to GPU convert (`State::Held -> State::Listed` +
        // `record_gpu_convert`).
        let gen1 = ring.begin_or_get_generation(1, 1, 0, 0);
        let _slots1 = ring.alloc(gen1, &form, 4, 2);
        assert_eq!(conveyor.list(1, 2), 0);
        ring.record_gpu_convert(gen1.generation);
        assert!(matches!(conveyor.state(1, 2), Some(State::Listed { record: 0, lists: 1 })));

        // 2. No speculative eviction of the pinned generation's conveyor record:
        //    even if layer 0 demands record 0 and `is_owned` were false, a
        //    `State::Listed` GPU-converting entry is NEVER evicted.
        assert_eq!(conveyor.evict_unowned_held_for(0, |_| true, |_, _| false), None);
        assert!(matches!(conveyor.state(1, 2), Some(State::Listed { record: 0, .. })));

        // 4. No concurrent host + GPU duplicate conversion: `held_without_landing`
        //    never yields a `State::Listed` GPU-converting entry.
        assert!(
            !conveyor.held_without_landing().iter().any(|&(l, e, _)| l == 1 && e == 2),
            "GPU-converting entry must never be eligible for host CPU conversion"
        );

        // 3. Cancel group 1 (`close_group_admission` + `finish_producer`) while
        //    GPU convert is still in flight: gen1 stays pinned until GPU convert
        //    finishes, but MUST NOT accept settlement credit or D2H warming
        //    while closed-but-pinned!
        assert!(ring.accepts_settlement_credit(gen1.generation));
        assert!(!ring.finish_producer(gen1.generation));
        assert!(ring.accepts_settlement_credit(gen1.generation), "open readers still accept credit");
        assert!(!ring.close_group_admission(1));
        assert!(ring.has_live_layer(1), "in-flight GPU convert must keep gen1 pinned across cancel");
        assert!(
            !ring.accepts_settlement_credit(gen1.generation),
            "closed-but-pinned cancelled generation must never be credited or D2H-warmed"
        );

        // GPU convert completes -> releases conveyor record 0 and retires gen1.
        conveyor.release(1, 2);
        assert!(conveyor.state(1, 2).is_none());
        assert!(ring.finish_gpu_convert(gen1.generation), "completing last GPU convert retires gen1");
        assert!(!ring.is_live(gen1.generation), "retired gen1 is not live (no stale arrival credited)");
        assert!(!ring.has_live_layer(1));

        // Slot reuse by `gen2`: a late/stale completion for `gen1` must NOT
        // be credited (`!is_live(gen1)`) and must NOT disturb `gen2`'s pin.
        let gen2 = ring.begin_or_get_generation(2, 1, 0, 0);
        let _slots2 = ring.alloc(gen2, &form, 4, 2);
        ring.record_gpu_convert(gen2.generation);
        assert!(!ring.is_live(gen1.generation));
        assert!(!ring.finish_gpu_convert(gen1.generation));
        assert!(ring.is_live(gen2.generation));
        assert!(ring.has_live_layer(1));
    }

    /// Derived Pillar C hit probability `1 - ((E - K) / E)^M`.
    #[test]
    fn pillar_c_hit_probability_gate() {
        // DeepSeek-V4.1: E=256, K=8.
        assert!(prefill_hit_probability(256, 8, 4096.0) > 0.999999);
        assert!(prefill_hit_probability(256, 8, 64.0) >= 0.8);
        assert!(prefill_hit_probability(256, 8, 16.0) < 0.8);
        // Qwen3.8: E=512, K=10.
        assert!(prefill_hit_probability(512, 10, 512.0) >= 0.8);
        assert!(prefill_hit_probability(512, 10, 16.0) < 0.8);
        // Edge cases.
        assert_eq!(prefill_hit_probability(256, 8, 0.0), 0.0);
        assert_eq!(prefill_hit_probability(0, 8, 100.0), 0.0);
        assert_eq!(prefill_hit_probability(8, 8, 1.0), 1.0);
    }

    #[test]
    fn prefill_prefetch_uses_read_admission_break_even_and_knee_bound() {
        use magnitude_cost_model::{ReadAdmission, ReadLine, Terms};
        let expert_bytes = 4 * 1024 * 1024;
        // Drive-knee queue bound derives from max(workers, ceil(knee / expert_bytes)).
        assert_eq!(super::ahead_queue_bound(32 * 1024 * 1024, expert_bytes, 4), 8);
        assert_eq!(super::ahead_queue_bound(6 * 1024 * 1024, expert_bytes, 4), 4);
        assert_eq!(super::ahead_queue_bound(4 * 1024 * 1024, expert_bytes, 12), 12);
        assert_eq!(super::ahead_queue_bound(0, expert_bytes, 0), 1);

        // High-latency / fast-bandwidth drive: break_even = t_bw / (lambda + t_bw)
        // = 0.2 ms / (0.8 ms + 0.2 ms) = 0.20, admitting hit_prob = 0.30 (which
        // the old hardcoded 0.80 threshold wrongly rejected).
        let drive_bound = Terms { drive: 1.0, ..Terms::default() };
        let fast_line = ReadLine::new(0.8e-3, 0.2e-3 / expert_bytes as f64).unwrap();
        let fast_adm = ReadAdmission::drive(drive_bound, Some(fast_line), None, None);
        assert!(super::admits_prefill_prefetch(0.30, &fast_adm, expert_bytes, 0.0));
        assert!(!super::admits_prefill_prefetch(0.10, &fast_adm, expert_bytes, 0.0));

        // Saturated low-latency drive: break_even = 0.9 ms / (0.1 ms + 0.9 ms) = 0.90,
        // rejecting hit_prob = 0.80 when idle = 0, but admitting when idle slack covers t_bw.
        let slow_line = ReadLine::new(0.1e-3, 0.9e-3 / expert_bytes as f64).unwrap();
        let slow_adm = ReadAdmission::drive(drive_bound, Some(slow_line), None, None);
        assert!(!super::admits_prefill_prefetch(0.80, &slow_adm, expert_bytes, 0.0));
        assert!(super::admits_prefill_prefetch(0.80, &slow_adm, expert_bytes, 0.9e-3));

        // Explicit `TailObservation::Unknown` defers before the first causal
        // layer observation; once observed, `ReadAdmission::break_even` is the
        // single priced owner (rejecting skewed 63% tail while admitting 98%
        // dense tail, with zero arbitrary 0.5 thresholds).
        let uniform_p = prefill_hit_probability(384, 8, 3864.0);
        assert_eq!(super::observed_cold_tail_hit_rate(super::TailObservation::Unknown, uniform_p), None);
        let skewed_p = super::observed_cold_tail_hit_rate(
            super::TailObservation::Observed { routed: 630, total: 1000 },
            uniform_p,
        )
        .unwrap();
        assert!((skewed_p - 0.63).abs() < 1e-9);
        assert!(!super::admits_prefill_prefetch(skewed_p, &slow_adm, expert_bytes, 0.0));
        let dense_p = super::observed_cold_tail_hit_rate(
            super::TailObservation::Observed { routed: 980, total: 1000 },
            uniform_p,
        )
        .unwrap();
        assert!((dense_p - 0.98).abs() < 1e-9);
        assert!(super::admits_prefill_prefetch(dense_p, &slow_adm, expert_bytes, 0.0));
        // On a fast-latency drive (`break_even = 0.20`), even a 30% observed
        // cold tail is admitted by `ReadAdmission` without any 0.5 floor blocking it.
        let low_p = super::observed_cold_tail_hit_rate(
            super::TailObservation::Observed { routed: 300, total: 1000 },
            uniform_p,
        )
        .unwrap();
        assert!(super::admits_prefill_prefetch(low_p, &fast_adm, expert_bytes, 0.0));
    }

    /// An unchanged route trace with speculative issue ON (altering `SetSlot`
    /// adoption/eviction states) vs OFF produces identical empirical `p_tail`
    /// over the exact same initially-cold set.
    #[test]
    fn cold_tail_observation_invariant_to_speculative_issue() {
        // 8 experts: 0..2 initially resident, 2..8 initially cold (6 cold).
        let initial_cold = vec![false, false, true, true, true, true, true, true];
        let mut tier_spec_off = super::Tier {
            group: 1,
            layer: 0,
            layer_window: 8,
            windows: 1,
            sets: vec![super::PassSet::new(0..1, 8)],
            group_routes: vec![None; 8],
            open_set: 0,
            cursor: None,
            taken: 1,
            served_windows: 0,
            places: Vec::new(),
            seeds: None,
            initial_cold: initial_cold.clone(),
            tail_recorded: false,
        };
        let mut tier_spec_on = super::Tier {
            group: 1,
            layer: 0,
            layer_window: 8,
            windows: 1,
            sets: vec![super::PassSet::new(0..1, 8)],
            group_routes: vec![None; 8],
            open_set: 0,
            cursor: None,
            taken: 1,
            served_windows: 0,
            places: Vec::new(),
            seeds: None,
            initial_cold,
            tail_recorded: false,
        };
        // Route experts 0 (resident), 2, 3, 5 (3 of 6 initially-cold -> p_tail = 0.5).
        for e in [0usize, 2, 3, 5] {
            tier_spec_off.record_route(e, 10, 1);
            tier_spec_on.record_route(e, 10, 1);
        }
        // Simulate speculative adoption / eviction mutating `sets` differently
        // on `tier_spec_on` vs `tier_spec_off` (e.g. cold slots marked Hit or
        // Active after speculative adoption).
        tier_spec_off.sets[0].experts[2] = super::SetSlot::Cold(super::ColdSlot {
            reader: 1,
            stage: super::ColdStage::Assigned,
            read: super::ColdRead::Deferred,
            ring_slot: None,
            scratch_slot: None,
        });
        tier_spec_on.sets[0].experts[2] = super::SetSlot::Hit;
        tier_spec_on.sets[0].experts[3] = super::SetSlot::Cold(super::ColdSlot {
            reader: 1,
            stage: super::ColdStage::Assigned,
            read: super::ColdRead::Active,
            ring_slot: None,
            scratch_slot: None,
        });
        let obs_off = super::count_initial_cold_routed(&tier_spec_off.initial_cold, &tier_spec_off.group_routes);
        let obs_on = super::count_initial_cold_routed(&tier_spec_on.initial_cold, &tier_spec_on.group_routes);
        assert_eq!(obs_off, (3, 6));
        assert_eq!(obs_on, obs_off, "empirical p_tail must be invariant to speculative issue/adoption/eviction");
    }

    /// `pe128` prompt-end recency decay (`2^{-M / 128}`) prioritizes experts
    /// routed in later prompt chunks over equal-count experts from earlier
    /// chunks while preserving the total unweighted prompt choice count, and
    /// ascending `pe_weight_bits` places the hottest prompt-end experts in the
    /// final round/wave.
    #[test]
    fn pe128_recency_weights_and_ascending_wave_order() {
        assert!((super::pe128_decay(0.0) - 1.0).abs() < 1e-12);
        assert!((super::pe128_decay(128.0) - 0.5).abs() < 1e-12);
        assert!((super::pe128_decay(256.0) - 0.25).abs() < 1e-12);

        let mut tier = super::Tier {
            group: 1,
            layer: 0,
            layer_window: 4,
            windows: 1,
            sets: Vec::new(),
            group_routes: vec![None; 4],
            open_set: 0,
            cursor: None,
            taken: 0,
            served_windows: 0,
            places: Vec::new(),
            seeds: None,
            initial_cold: vec![true; 4],
            tail_recorded: false,
        };
        // Chunk 0 (128 tokens): expert 0 routed 200 times, expert 1 routed 100 times.
        tier.record_route(0, 200, 1);
        tier.record_route(1, 100, 1);
        // Chunk 1 (256 tokens): decays chunk 0 by 2^{-256/128} = 0.25 ->
        // expert 0 has pe_weight = 50, expert 1 has pe_weight = 25;
        // expert 2 routed 150 times (pe_weight = 150), expert 3 routed 300 times (pe_weight = 300).
        tier.decay_routes(super::pe128_decay(256.0));
        tier.record_route(2, 150, 2);
        tier.record_route(3, 300, 2);

        let routed = tier.pe_routed();
        let by_expert: std::collections::HashMap<usize, u32> =
            routed.iter().map(|&(e, c, _)| (e, c)).collect();
        // Expert 2 (150 in final chunk) must outrank expert 0 (200 in earlier chunk).
        assert!(by_expert[&2] > by_expert[&0], "final chunk expert must outrank earlier chunk: {by_expert:?}");
        assert!(by_expert[&3] > by_expert[&2]);
        assert!(by_expert[&0] > by_expert[&1]);
        // Preserves total unweighted choice count (200 + 100 + 150 + 300 = 750) within rounding.
        let sum: u32 = by_expert.values().sum();
        assert!((sum as i64 - 750).abs() <= 4, "scaled total {sum} should match raw 750");

        // Ascending pe_weight_bits places coldest experts first and hottest prompt-end
        // experts in the final wave.
        let mut wave = vec![3, 0, 2, 1];
        wave.sort_by_key(|&e| tier.pe_weight_bits(e));
        assert_eq!(wave, vec![1, 0, 2, 3]);
    }
}
