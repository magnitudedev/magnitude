//! Decode requests (`routed_route_streamed`): each expert neither the bank
//! nor its host tier holds (the device serves the tier's itself) lands
//! into a ready record of its layer's group (`experts::landing`): landed by
//! its hint's read, or read now into staging, each expert by a read of its
//! own. Each choice's record is written as its expert lands, so no landing
//! waits for another's read, and the request's slot is answered as its
//! last lands; a landing is no promotion into the bank, which the ranking
//! alone decides (`promotions`). Where the bank places (unified memory)
//! every miss read now or later lands on the device, its read's end
//! appending it to the layer's landing list, which the step's landing
//! launch converts as it lands (`landing::DeviceLanding`); one whose read
//! ahead is in flight lands where that read lands, on the host.
//!
//! A request is served in two parts. The request service's look ([`Look`])
//! takes the device's request with no lock of residency's and decides
//! nothing: each absent expert lacked by the read path's mirror
//! (`host_records::InboundTable`), whose word it claims, is read at once
//! into a staging record taken from the pool (`staging::StagingPool`), its
//! ranges from the load's read table (`core::ReadTable`). Residency's pass
//! then serves the request ([`Decode::serve`]): it claims each read's
//! record, joins its landing and does the request's accounting, and
//! serves every other absent expert (kept, landing already, or one the look
//! could not read) as before. A read's landing runs once both its read has
//! ended and its record is claimed (`prefetch::Join`), so neither waits
//! for the other.

use crate::experts::layout::FileRequest;
use super::{Shared, Step};
use super::core::{At, Core, ReadTable, RoutingRecord};
use super::prefetch::{self, Landings, Named, Naming, Posting, Prefetch, Reading};
use super::telemetry::{Anticipation, RequestCost};
use crate::experts::directory::{HostRecord, Park};
use crate::experts::host_records::{Claim, Demand, Grant, InboundTable, Located};
use crate::experts::landing::{Answer, Source};
use crate::experts::staging::{Staged, StagingPool};
use crate::experts::{ExchangeTable, Words};
use crate::planning::RegionWords;
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

/// What serving a decode request reads and writes: the core, the staging,
/// the shared interest ledger, and what the watcher shares with the steps.
pub(super) struct Serving<'a> {
    pub(super) core: &'a mut Core,
    pub(super) prefetch: &'a mut Prefetch,
    pub(super) ledger: &'a mut crate::experts::interest::Ledger,
    pub(super) shared: &'a Arc<Shared>,
}

/// Fail step `sequence`'s file request of `layer`: the failure is recorded,
/// then published (the slot's failure), so its wait returns, sourcing
/// nothing.
pub(super) fn fail(core: &Core, shared: &Shared, layer: usize, sequence: Step, reason: String) {
    shared.steps.fail(sequence, reason);
    core.layers[layer].file.answer(sequence, 0, true);
    shared.events().notify();
    shared.parks.settle();
}

/// What the look reads of a streamed layer: its file table, its policy
/// words and its experts.
struct Watched {
    file: ExchangeTable,
    policy: Words,
    experts: usize,
    stack: usize,
}

/// The request service's look at the device's decode requests, taken
/// before residency's lock: what it reads, fixed at load, and per layer the
/// last request it took.
pub(super) struct Look {
    layers: Vec<Watched>,
    words: RegionWords,
    table: Arc<ReadTable>,
    staging: Arc<StagingPool>,
    inbound: Arc<InboundTable>,
    overflow: Arc<crate::experts::overflow::HostOverflow>,
    /// Per layer, the last request taken.
    served: Vec<Step>,
}

/// A request the look took ([`Look::look`]): its step and layer, when it
/// was noticed, each choice's expert (none for a held one), its absent
/// experts, and the reads it posted of those it claimed, if any.
pub(super) struct Posted {
    pub(super) sequence: Step,
    pub(super) layer: usize,
    noticed: Instant,
    choices: Vec<Option<usize>>,
    absent: Vec<usize>,
    read: Option<PostedRead>,
    consumed: bool,
}

impl Drop for Posted {
    fn drop(&mut self) {
        if !self.consumed && !std::thread::panicking() {
            panic!(
                "Posted request (layer {}, step {}) dropped without being served or given up",
                self.layer, self.sequence
            );
        }
    }
}

/// The reads a look posted of a request's experts, all at one instant
/// (`submitted`): each one's expert, staging record, and its posting, or
/// why the read engine took none.
struct PostedRead {
    landings: Vec<(usize, u32, Result<Posting, String>)>,
    submitted: Instant,
}

impl PostedRead {
    /// Whether it reads `expert`.
    fn reads(&self, expert: usize) -> bool {
        self.landings.iter().any(|&(read, ..)| read == expert)
    }
}

/// When the look began, for the read timeline: the previous pass's end and
/// the look's start.
#[derive(Clone, Copy)]
pub(super) struct Began {
    pub(super) ended: Instant,
    pub(super) looked: Instant,
}

impl Look {
    /// The look at `core`'s layers, its reads into `staging`.
    pub(super) fn new(core: &Core, staging: Arc<StagingPool>) -> Self {
        Self {
            layers: core
                .layers
                .iter()
                .map(|layer| Watched { file: layer.file.clone(), policy: layer.policy.clone(), experts: layer.experts, stack: layer.stack })
                .collect(),
            words: core.extents.words,
            table: core.table.clone(),
            staging,
            inbound: core.directory.inbound(),
            overflow: core.overflow.clone(),
            served: vec![0; core.layers.len()],
        }
    }

    /// Each layer's last request taken.
    pub(super) fn served(&self) -> &[Step] {
        &self.served
    }

    /// Layer `layer`'s earliest file request not yet taken, taken now, by
    /// its step: none while every slot's request is taken, not yet
    /// host-visible (`Parks::decode_visible_end`), or of a step ended (read
    /// now: steps end beside the request service; one a device error ended,
    /// which no launch waits for). A layer's requests come in step order,
    /// the device's.
    fn request(&mut self, shared: &Shared, layer: usize, parked: bool) -> Option<Step> {
        let file = &self.layers[layer].file;
        let live = shared.steps.live();
        let visible_end = shared.parks.decode_visible_end(layer, parked, live.end);
        let unserved = live.start.max(self.served[layer] + 1)..visible_end;
        if unserved.is_empty() {
            return None;
        }
        let sequence = file.earliest_requested(unserved, 0, |step| !shared.steps.ended(step))?;
        self.served[layer] = sequence;
        Some(sequence)
    }

    /// Rewind `served[layer]` if a posted request could not be served (e.g.
    /// `rehoming` started between `Look::look` and acquiring `Residency`) so
    /// the next look after rehoming observes the request again.
    pub(super) fn rewind(&mut self, layer: usize, sequence: Step) {
        if self.served[layer] == sequence {
            self.served[layer] = sequence.saturating_sub(1);
        }
    }

    /// Take each layer's next request where the device's requests are the
    /// host's to read (`Parks::decode_visible_end`: parked at a `Park`,
    /// waiting in kernels, or unified `DecodeFront` completed on a
    /// boundary-parked backend), each read posted at once ([`Self::post`]):
    /// a request's reads are the step's critical path, and nothing of
    /// residency's stands before them.
    pub(super) fn look(&mut self, shared: &Shared, began: Began) -> Vec<Posted> {
        if shared.is_rehoming() {
            return Vec::new();
        }
        let parked = shared.parks.parked();
        (0..self.layers.len())
            .filter_map(|layer| {
                let sequence = self.request(shared, layer, parked)?;
                let posted = self.post(sequence, layer, began);
                shared.telemetry.engagement().on_layer_request(posted.noticed);
                Some(posted)
            })
            .collect()
    }

    /// Take step `sequence`'s request at `layer` and post a read of each
    /// absent expert whose word it claims while a staging record is free,
    /// each its own read engine request, all of one want, so they read in
    /// the order posted and each lands as it ends; every other absent
    /// expert is left to residency's pass.
    fn post(&mut self, sequence: Step, layer: usize, began: Began) -> Posted {
        let noticed = Instant::now();
        if let (Some(ended), Some(looked)) = (seismic_io::timeline::stamp(began.ended), seismic_io::timeline::stamp(began.looked)) {
            seismic_io::timeline::note_at(noticed, seismic_io::timeline::Kind::Noted("pass"), sequence, (layer as i64, looked as i64, looked as i64));
            seismic_io::timeline::note_at(noticed, seismic_io::timeline::Kind::Noted("pass_ended"), sequence, (layer as i64, ended as i64, 0));
        }
        let watched = &self.layers[layer];
        // No wait is encoded where the word is set, so a request there would
        // leave its choices unsourced: an invariant violation, which ends
        // serving (`Requests::serve`).
        assert_eq!(
            watched.policy.load(magnitude_kernels::entries::constants::POLICY_RESOLVED as usize),
            0,
            "step {sequence} requested the file at layer {layer}, whose experts cannot be absent"
        );
        let (file, experts, width) = (&watched.file, watched.experts, self.words.choices);
        let count = file.load(sequence, 0, FileRequest::COUNT);
        // The route requests at most the decode form's choices, each an
        // absent expert or -1 - a held one (routed.seismic).
        let count = usize::try_from(count)
            .ok()
            .filter(|&count| count as u64 <= width)
            .unwrap_or_else(|| panic!("a file request of {count} choices"));
        let mut absent: Vec<usize> = Vec::new();
        let mut choices = Vec::with_capacity(count);
        for choice in 0..count {
            let entry = FileRequest::entry(choice as u64);
            let word = file.load(sequence, 0, entry + FileRequest::CHOICE);
            // No record is the step's until its landing writes it
            // (`parked_reads`).
            file.store(sequence, 0, entry + FileRequest::RECORD, -1);
            match usize::try_from(word) {
                Ok(expert) => {
                    assert!(expert < experts, "a request names expert {word} of {experts}");
                    if !absent.contains(&expert) {
                        absent.push(expert);
                    }
                    choices.push(Some(expert));
                }
                Err(_) => {
                    let held = -1 - i64::from(word);
                    assert!((0..experts as i64).contains(&held), "a request names held choice {word} of {experts} experts");
                    choices.push(None);
                }
            }
        }
        seismic_io::timeline::note_at(noticed, seismic_io::timeline::Kind::Noted("notice"), sequence, (layer as i64, absent.len() as i64, count as i64));
        // Each absent expert lacked, its word claimed, into a staging
        // record: those taken beyond the claims go back.
        let mut free = self.staging.take_up_to_within(absent.len(), self.table.staging_limit(layer));
        let mut claimed = Vec::new();
        for &expert in &absent {
            if free.is_empty() {
                break;
            }
            // Already resident in pageable `HostOverflow`: skip NVMe disk read
            // and let `Decode::resume` restore directly into `HostTier` (~35 µs).
            if self.overflow.contains((watched.stack, expert)) {
                continue;
            }
            if !self.inbound.claim((watched.stack, expert)) {
                continue;
            }
            claimed.push((expert, free.pop().expect("a free record, looked at above")));
        }
        for record in free {
            self.staging.release(record);
        }
        let read = (!claimed.is_empty()).then(|| {
            let reading = claimed.len() as i64;
            seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("decided"), sequence, (layer as i64, reading, 0));
            let submitted = Instant::now();
            let landings = claimed
                .into_iter()
                .map(|(expert, record)| (expert, record, read_demand(&self.table, (layer, expert), record, sequence, reading)))
                .collect();
            PostedRead { landings, submitted }
        });
        Posted { sequence, layer, noticed, choices, absent, read, consumed: false }
    }
}

/// Post a read of `staged` into staging record `record` at demand, for
/// step `sequence`'s request: the one way a request reads its own miss, as
/// the look posts it (`reading`, the reads it posted together) and as a miss
/// that waited for records is read (`reading` -1). A read ahead the request
/// finds is the ledger's to hasten (`Prefetch::want`).
fn read_demand(table: &ReadTable, (layer, expert): Staged, record: u32, sequence: Step, reading: i64) -> Result<Posting, String> {
    let posting = prefetch::post(
        table,
        table.reads(layer, expert, record),
        table.tensor_count(layer),
        seismic_io::Want::now(),
        table.demand_alignment(layer),
    );
    if let Ok(posting) = &posting {
        for request in posting.ticket.requests() {
            seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("demand"), request, (layer as i64, sequence as i64, reading));
        }
    }
    posting
}

/// How a request's absent expert lands: read now, the look's posted read
/// of it, its tier record
/// claimed as residency serves it; already landed in a tier record; or once
/// its read ahead (a hint's or the cover's, hastened to demand) has
/// landed, or, the look having read nothing of it (no staging record free,
/// or it was not lacked then and is now), once a staging and a tier record
/// are (`Waiting`): a shortage of records is backpressure, never a failure,
/// and never a wait of the request service.
enum Plan {
    Posted,
    Unread(Unread),
}

/// How an absent expert read by nothing now lands ([`Plan`]): kept already
/// in tier record `tier`; waiting for the landing in flight that reads it
/// (`Reading`); or waiting for a staging or tier record before it is read
/// (`Waits`).
enum Unread {
    Kept(u32),
    Reading,
    Waits,
}

/// An absent expert of a served request waiting for its read ahead's
/// landing, or to be read (`record`: once it found no staging or tier
/// record free): its choices' answer, its rows, and the request's point.
struct Waiting {
    at: At,
    expert: usize,
    answer: Answer,
    rows: BTreeSet<usize>,
    named: Instant,
    record: bool,
}

/// A served request's posted reads some of whose records were short as it
/// was served: its `landings` wait for them, in order, their reads running
/// or ended ([`prefetch::Join`]); the others land as they would. Its host
/// landings' measure, where the host lands them.
struct Unclaimed {
    at: At,
    naming: Naming,
    landings: Vec<Landing>,
    measured: Arc<Landings>,
}

/// A posted read's landing of one expert: its staging record and posting,
/// and its request's rows and answer.
struct Landing {
    expert: usize,
    record: u32,
    posting: Posting,
    rows: BTreeSet<usize>,
    answer: Answer,
}

/// The decode requests served: the landings waiting for a record, and the
/// posted reads waiting for theirs.
pub(super) struct Decode {
    waiting: Vec<Waiting>,
    unclaimed: Vec<Unclaimed>,
}

impl Decode {
    /// The misses waiting, for the exchange's watchdog: each one's step,
    /// layer and expert, and since when its request named it.
    pub(super) fn describe(&self) -> String {
        let waiting = self
            .waiting
            .iter()
            .map(|waiting| format!("step {} layer {} expert {} for {:?}", waiting.at.point.sequence, waiting.at.point.layer, waiting.expert, waiting.named.elapsed()))
            .chain(self.unclaimed.iter().map(|unclaimed| {
                format!("step {} layer {} read awaiting tier records for {:?}", unclaimed.at.point.sequence, unclaimed.at.point.layer, unclaimed.naming.named.elapsed())
            }))
            .collect::<Vec<_>>();
        format!("misses waiting [{}]", waiting.join("; "))
    }
}

/// The records the device may still read at or after its park at `layer`
/// of step `sequence` (its landing launch) that its route resolved there (its
/// routing record's sources), each as (group, record) of the records the
/// host lands into (`landing::Source`, under every placer); those
/// answered for its request are outstanding answers, which nothing takes
/// (`HostRecords::answer`). Every other resolution a record is freed past
/// lies before the park
/// ([`super::super::directory::Directory::release`]). Its routing record
/// is the parked step's, read while the step holds it
/// ([`RoutingRecord::copy`]): none once the step ended, the device past
/// its park, when a later step of its slot may be rewriting the record.
pub(super) fn parked_reads(core: &Core, shared: &Shared, layer: usize, sequence: Step) -> Option<Vec<(usize, u32)>> {
    let placer = core.extents.placer;
    let group = core.layers[layer].group;
    let record = |word: i32| match Source::of(placer, word) {
        Source::Host(record) => Some((group, record as u32)),
        Source::Absent | Source::Device => None,
    };
    let copied = shared.steps.while_owned(sequence, |owned| RoutingRecord::copy(owned, &core.layers[layer].routing, core.extents.words))?;
    let routing = RoutingRecord::read(copied, core.extents.words, layer);
    Some(routing.choices().filter_map(|(_, source)| record(source)).collect())
}

/// Claim a demand landing of `staged` for `demand`, the device parked at
/// `park` (`Directory::claim_demand`): kept
/// or landing already, that (a lacked expert's alone); else a ready tier
/// record of its group, one the reserve holds ready (its graces released at
/// the park, `Directory::release`), or one a kept record's unmapping frees
/// at once, the unmapping stored (by the host records, its one writer)
/// before any landing writes the record; never one a resolution at or after
/// the park may name ([`parked_reads`]), nor a request's outstanding answer
/// (`HostRecords::answer`). The record taken answers the parked request
/// once it lands. None once the parked step ended: nothing waits on it.
fn demand_claim(core: &mut Core, shared: &Shared, (layer, expert): Staged, demand: Demand, park: &Park) -> Option<Claim> {
    let read = parked_reads(core, shared, layer, park.point.sequence)?;
    core.directory.release(park, &read);
    let claim = core.directory.claim_demand((core.stack(layer), expert), demand, &read, park);
    if let Claim::Taken(ref grant) = claim {
        shared
            .transport
            .bump_source_generation(core.layers[layer].group, grant.record() as usize);
    }
    Some(claim)
}

/// Give up a posted read of `expert` at `layer` into staging record
/// `record`, whose record was never claimed: its expert is lacked again,
/// the read's pieces not yet taken are cancelled, and its staging frees as
/// the read ends (`Join::claimed`), at once where the read engine took
/// none. Until then the record stays taken, so the load's traffic is not
/// quiet (`Prefetch::outstanding`).
fn give_up(core: &mut Core, prefetch: &Prefetch, shared: &Shared, (layer, expert): Staged, record: u32, posting: Option<Posting>) {
    core.directory.unposted(core.stack(layer), expert);
    let (staging, events) = (prefetch.staging.clone(), shared.events().clone());
    let free = move || {
        staging.release(record);
        events.notify();
    };
    match posting {
        None => free(),
        Some(Posting { mut ticket, join, .. }) => {
            ticket.cancel();
            join.claimed(move |_, _| {
                // Every request of the ticket has ended: dropping it waits
                // for none.
                drop(ticket);
                free();
            });
        }
    }
}

/// Tier records for a posted read's landings of `experts` at `layer`, the
/// device parked at `parked`, in order: each claimed while the tier has
/// one, and none for it and every later one once it is short. The one rule
/// a posted read's landings claim by, as residency serves its request and
/// as they resume (`Decode::resume`), so they claim in the order they were
/// read.
fn posted_claims(core: &mut Core, shared: &Shared, layer: usize, experts: impl IntoIterator<Item = usize>, park: &Park) -> Vec<Option<Grant>> {
    let experts: Vec<usize> = experts.into_iter().collect();
    if experts.is_empty() {
        return Vec::new();
    }
    let Some(read) = parked_reads(core, shared, layer, park.point.sequence) else {
        return (0..experts.len()).map(|_| None).collect();
    };
    core.directory.release(park, &read);
    let group = core.layers[layer].group;
    let mut short = false;
    experts
        .into_iter()
        .map(|expert| {
            if short {
                return None;
            }
            let grant = match core.directory.claim_demand((core.stack(layer), expert), Demand::Posted, &read, park) {
                Claim::Taken(grant) => {
                    shared
                        .transport
                        .bump_source_generation(group, grant.record() as usize);
                    Some(grant)
                }
                Claim::Short => None,
                Claim::Kept(_) | Claim::Landing => {
                    unreachable!("a posted read's claim finds its expert lacked")
                }
            };
            short |= grant.is_none();
            grant
        })
        .collect()
}

/// Whether step `sequence`'s request at `layer` ended: its step retired or
/// failed, or its request failed. Nothing waits on its answers.
fn request_ended(core: &Core, shared: &Shared, layer: usize, sequence: Step) -> bool {
    shared.steps.ended(sequence) || core.layers[layer].file.answer_of(sequence, 0) == Some(crate::experts::exchange::Answer::Failed)
}

impl Posted {
    /// Give up this request's posted reads, serving having ended before
    /// residency served it ([`give_up`]); its choices are refused with the
    /// rest (`liveness::refuse`). Whether it posted any.
    pub(super) fn give_up(mut self, core: &mut Core, prefetch: &Prefetch, shared: &Shared) -> bool {
        self.consumed = true;
        let Some(PostedRead { landings, .. }) = self.read.take() else {
            return false;
        };
        for (expert, record, posting) in landings {
            give_up(core, prefetch, shared, (self.layer, expert), record, posting.ok());
        }
        true
    }

    fn take_parts(mut self) -> (Instant, Vec<Option<usize>>, Vec<usize>, Option<PostedRead>) {
        self.consumed = true;
        (
            self.noticed,
            std::mem::take(&mut self.choices),
            std::mem::take(&mut self.absent),
            self.read.take(),
        )
    }
}

impl Decode {
    pub(super) fn new() -> Self {
        Self { waiting: Vec::new(), unclaimed: Vec::new() }
    }

    /// Carry what waits: the posted reads still short of tier records
    /// claim them, and each waiting expert its tier keeps now (its read
    /// ahead landed) is answered, each whose read ahead still runs passed
    /// over, and the rest a staging and a tier record are free for read
    /// now and answered as it lands, in the order they waited; one of a step
    /// that ended (retired, or failed) is dropped, as its launches returned.
    /// The landings that ended are learned first (`Prefetch::settle`), so a
    /// miss waits for its read ahead's landing alone, never for residency's
    /// next turn to learn it. True when any landing was learned, or any
    /// miss claimed, answered, landed or dropped.
    pub(super) fn resume(&mut self, serving: Serving<'_>) -> bool {
        let Serving { core, prefetch, ledger, shared } = serving;
        let mut progressed = !(self.waiting.is_empty() && self.unclaimed.is_empty()) && prefetch.settle(&mut core.directory, ledger, shared).0;
        let ended = |core: &Core, at: At| request_ended(core, shared, at.point.layer, at.point.sequence);
        for mut unclaimed in std::mem::take(&mut self.unclaimed) {
            let (at, layer) = (unclaimed.at, unclaimed.at.point.layer);
            if ended(core, at) {
                for Landing { expert, record, posting, .. } in unclaimed.landings {
                    give_up(core, prefetch, shared, (layer, expert), record, Some(posting));
                }
                progressed = true;
                continue;
            }
            let park = shared.steps.park(at.point, core.layers.len());
            let landings = std::mem::take(&mut unclaimed.landings);
            let grants = posted_claims(core, shared, layer, landings.iter().map(|landing| landing.expert), &park);
            let mut claimed = Vec::new();
            for (landing, grant) in landings.into_iter().zip(grants) {
                match grant {
                    Some(grant) => claimed.push((landing, grant)),
                    None => unclaimed.landings.push(landing),
                }
            }
            if !claimed.is_empty() {
                land(core, prefetch, shared, &unclaimed, claimed);
                progressed = true;
            }
            if !unclaimed.landings.is_empty() {
                self.unclaimed.push(unclaimed);
            }
        }
        let mut waiting = std::mem::take(&mut self.waiting);
        waiting.retain(|waits| {
            if ended(core, waits.at) {
                progressed = true;
                return false;
            }
            true
        });
        let mut index = 0;
        while let Some(waits) = waiting.get(index) {
            let (layer, expert) = (waits.at.point.layer, waits.expert);
            let stack = core.stack(layer);
            let staged = (layer, expert);
            match core.directory.located(stack, expert) {
                // Kept already (landed meanwhile by its read ahead), or
                // graced, taken back as it was: answered with its record.
                Located::Kept(tier) | Located::Graced(tier) => {
                    core.directory.answer(stack, HostRecord(tier), waits.at.point);
                    waiting.remove(index).answer.publish(Some(tier));
                    progressed = true;
                    continue;
                }
                // A landing of it is in flight, hastened to demand as the
                // ledger orders it (one may have begun since its request
                // was served, the cover's): it lands it, or fails and lacks
                // it again.
                Located::Landing => {
                    let at = waits.at;
                    prefetch.want(core, ledger, shared, at, &[expert]);
                    index += 1;
                    continue;
                }
                Located::Lacked => {}
            }
            // A record to read it into: none free (a failed step's read
            // still holds one) waits for one, its landing's end an event.
            // Short of a record: waits for one, counted once.
            let short = |waiting: &mut Vec<Waiting>| {
                let waits = &mut waiting[index];
                if !std::mem::replace(&mut waits.record, true) {
                    shared.landings.waits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            };
            // Fast path: already converted in pageable `HostOverflow` RAM ->
            // restore directly into a claimed `HostTier` record with zero NVMe
            // I/O, zero staging slot, and zero CPU format conversion (~35 µs).
            if let Some(payload) = core.overflow.get((stack, expert)) {
                let park = shared.steps.park(waits.at.point, core.layers.len());
                let grant = match demand_claim(core, shared, staged, Demand::Lacked, &park) {
                    Some(Claim::Taken(grant)) => grant,
                    None => {
                        waiting.remove(index);
                        progressed = true;
                        continue;
                    }
                    Some(_) => {
                        short(&mut waiting);
                        break;
                    }
                };
                let tier = grant.record();
                let group = core.layers[layer].group;
                let tier_tensors = core.groups[group]
                    .tier
                    .as_ref()
                    .expect("HostOverflow restore requires a HostTier");
                // SAFETY: `grant` exclusively owns `Host::Landing` record `tier`
                // (unmapped, no concurrent GPU or CPU reader/writer).
                unsafe {
                    crate::experts::overflow::HostOverflow::copy_to_tier(&payload, tier_tensors, tier);
                }
                // Remove from `HostOverflow` after restoring into `HostTier` so
                // `VRAM ⊥ HostTier ⊥ HostOverflow` stays strictly disjoint (1-for-1
                // lossless swap with the cold victim captured in `refill_tier`).
                core.overflow.remove((stack, expert));
                grant.map();
                core.directory.landed(stack, HostRecord(tier), expert, Some(waits.at.point.sequence));
                core.directory.answer(stack, HostRecord(tier), waits.at.point);
                let waits = waiting.remove(index);
                if waits.record {
                    crate::experts::landing::LandingAccount::add(&shared.landings.waited, waits.named.elapsed());
                }
                waits.answer.publish(Some(tier));
                progressed = true;
                continue;
            }
            let Some(record) = prefetch.staging.take_beyond_within(0, core.table.staging_limit(layer)) else {
                short(&mut waiting);
                break;
            };
            let park = shared.steps.park(waits.at.point, core.layers.len());
            // Lacked, as located above: a claim takes a record, or finds
            // none ready (or a posted read claimed it since); a step that
            // ended since claims nothing and is dropped.
            let grant = match demand_claim(core, shared, staged, Demand::Lacked, &park) {
                Some(Claim::Taken(grant)) => grant,
                None => {
                    prefetch.staging.release(record);
                    waiting.remove(index);
                    progressed = true;
                    continue;
                }
                Some(_) => {
                    prefetch.staging.release(record);
                    short(&mut waiting);
                    break;
                }
            };
            let tier = grant.record();
            let waits = waiting.remove(index);
            progressed = true;
            if waits.record {
                crate::experts::landing::LandingAccount::add(&shared.landings.waited, waits.named.elapsed());
            }
            let naming = Naming { layer, sequence: waits.at.point.sequence, named: waits.named };
            match read_demand(&core.table, staged, record, naming.sequence, -1) {
                Ok(posting) => {
                    seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("plan"), naming.sequence, (layer as i64, expert as i64, 5));
                    prefetch::account(&[&posting], naming, None, shared);
                    let named = Named { expert, posting, staged: record, grant, rows: waits.rows, answer: waits.answer };
                    prefetch.demand(core, named, naming, waits.at.point, &Landings::new(layer, 1), shared);
                }
                // The read was never made: as a failed read, only the rows that named the
                // expert fail, and its wait is answered with none, so the rest of the step serves.
                Err(reason) => {
                    core.directory.unlanded(stack, HostRecord(tier));
                    prefetch.staging.release(record);
                    shared.steps.fail_request_rows(naming.sequence, layer, &waits.rows, reason);
                    waits.answer.publish(None);
                }
            }
        }
        self.waiting = waiting;
        progressed
    }

    /// Serve the request the look posted, `at` its point, the device past
    /// every point before it: its posted read's tier records claimed and
    /// its landings joined to the read (each runs once both have come); its
    /// other absent experts each answered (kept), waiting for its landing in
    /// flight (hastened to demand), or waiting for records; and the
    /// request's accounting.
    pub(super) fn serve(&mut self, posted: Posted, at: At, serving: Serving<'_>) {
        let Serving { core, prefetch, ledger, shared } = serving;
        // A request whose step ended before residency served it is given
        // up: its posted read's staging frees as it ends.
        if request_ended(core, shared, posted.layer, posted.sequence) {
            posted.give_up(core, prefetch, shared);
            return;
        }
        let (started, choices, absent, read) = posted.take_parts();
        let point = at.point;
        let (layer, sequence) = (point.layer, point.sequence);
        let width = core.extents.words.choices;
        let file = core.layers[layer].file.clone();
        // Choice c = m K + k is row m's (routed.seismic): the rows that
        // named an expert, which its read's failure fails alone, and the
        // choices its landing answers.
        let per_row = core.extents.selected;
        let named = |expert: usize| choices.iter().enumerate().filter(move |(_, named)| **named == Some(expert)).map(|(choice, _)| choice);
        let rows_of = |expert: usize| named(expert).map(|choice| choice / per_row).collect::<BTreeSet<_>>();
        let placer = core.extents.placer;
        // Each absent expert answers once, the last the slot.
        let pending = Arc::new(std::sync::atomic::AtomicUsize::new(absent.len()));
        let answer_of = |expert: usize| Answer {
            layer,
            file: file.clone(),
            sequence,
            choices: named(expert).collect(),
            pending: pending.clone(),
            placer,
            steps: shared.steps.clone(),
            parks: shared.parks.clone(),
        };
        let naming = Naming { layer, sequence, named: started };
        // Each absent expert's landing: the look's read, a read ahead's,
        // hastened to demand (reading), or one read once records are free.
        // The request's lead is the layers since its last read a route
        // issued was submitted: none where every miss had landed already, a
        // read it never saw. A read no route issued (the cover's, or another
        // request's) is a demand's to it: no prediction made it.
        let mut served = RequestCost { missed: absent.clone(), ..RequestCost::default() };
        let mut plans = Vec::with_capacity(absent.len());
        let mut lead: Option<u64> = None;
        let record_bytes = core.layers[layer].expert_bytes();
        let stack = core.stack(layer);
        for &expert in &absent {
            let staged = (stack, expert);
            let mut taken_from = |from: At| {
                let layers = from.runs_until(at);
                lead = Some(lead.map_or(layers, |lead| lead.min(layers)));
            };
            let (plan, anticipation) = match read.as_ref().is_some_and(|read| read.reads(expert)) {
                true => {
                    shared.telemetry.engagement().record_exposed(record_bytes);
                    (Plan::Posted, Some(Anticipation::Demand))
                }
                false => match core.directory.located(stack, expert) {
                    // Kept already: landed after the route resolved it (a
                    // read ahead's that ended and settled since), or graced
                    // since and taken back as it was ([`HostRecords::answer`]):
                    // answered with its record, an outstanding answer from
                    // now, which no claim of the request's other misses takes.
                    Located::Kept(tier) | Located::Graced(tier) => {
                        core.directory.answer(stack, HostRecord(tier), point);
                        if let Some(lp) = prefetch.take_landed_prefetch(staged) {
                            shared.telemetry.engagement().record_landed_hit(lp.bytes, lp.carryover);
                        }
                        (Plan::Unread(Unread::Kept(tier)), None)
                    }
                    // A landing of it is in flight, whoever's (a read ahead's,
                    // carryover's, the cover's, another request's): it waits
                    // for it, hastened to demand ([`Prefetch::want`], below).
                    Located::Landing => match prefetch.reading(staged) {
                        Some(Reading::Predicted(issued)) => {
                            taken_from(issued);
                            prefetch.mark_inbound_hit(staged);
                            shared.telemetry.engagement().record_staged_hit(record_bytes, false);
                            (Plan::Unread(Unread::Reading), Some(Anticipation::Reading))
                        }
                        Some(Reading::Carryover) => {
                            prefetch.mark_inbound_hit(staged);
                            shared.telemetry.engagement().record_staged_hit(record_bytes, true);
                            (Plan::Unread(Unread::Reading), Some(Anticipation::Demand))
                        }
                        Some(Reading::Unpredicted) | None => {
                            shared.telemetry.engagement().record_exposed(record_bytes);
                            (Plan::Unread(Unread::Reading), Some(Anticipation::Demand))
                        }
                    },
                    // The look read nothing of it: if held in pageable
                    // `HostOverflow`, `Decode::resume` restores it directly
                    // from RAM with 0 SSD bytes; else it waits for SSD records.
                    Located::Lacked => {
                        if core.overflow.contains(staged) {
                            (Plan::Unread(Unread::Waits), None)
                        } else {
                            shared.telemetry.engagement().record_exposed(record_bytes);
                            (Plan::Unread(Unread::Waits), Some(Anticipation::Demand))
                        }
                    }
                },
            };
            let code = match (&plan, anticipation) {
                (Plan::Unread(Unread::Kept(_)), _) => 0,
                (_, Some(Anticipation::Reading)) => 1,
                (Plan::Unread(Unread::Reading), _) => 2,
                (Plan::Unread(Unread::Waits), _) => 3,
                _ => 4,
            };
            seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("plan"), sequence, (layer as i64, expert as i64, code));
            // A miss kept already reads nothing: no read miss, nor its bytes.
            match anticipation {
                Some(anticipation) => served.anticipated[anticipation as usize] += 1,
                None => served.missed.retain(|&missed| missed != expert),
            }
            plans.push((expert, plan));
        }
        // Every absent expert is wanted now, certainly: the ledger hastens
        // each read ahead it finds to demand.
        prefetch.want(core, ledger, shared, at, &absent);
        // The posted reads' records, each claimed now (of a read the engine
        // took): a short tier leaves its landing waiting for one, its read
        // in flight (`Self::resume`).
        let read = read.map(|read| {
            let posted = read.landings.iter().filter(|(.., posting)| posting.is_ok()).map(|&(expert, ..)| expert);
            let grants = posted_claims(core, shared, layer, posted, &shared.steps.park(point, core.layers.len()));
            (read, grants)
        });
        let short = read.as_ref().map_or(0, |(_, grants): &(PostedRead, Vec<Option<Grant>>)| grants.iter().filter(|grant| grant.is_none()).count());
        seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("claimed"), sequence, (layer as i64, read.as_ref().map_or(0, |(read, _)| read.landings.len()) as i64, short as i64));
        let has_read = read.is_some();
        if has_read {
            lead = Some(0);
        }
        served.lead = lead;
        served.misses = served.missed.len() as u64;
        served.bytes = served.misses * record_bytes;
        served.parked = started.elapsed();
        // Counted before any answer, which releases the device to complete
        // the step: no landing is registered yet, nor answer published.
        shared.telemetry.serve(layer, sequence, served);
        // Retire passed read-ahead interests (any needed expert in `absent` was
        // already hastened above) before publishing answers so unneeded hints
        // are cancelled before the device moves on.
        prefetch.pass(core, ledger, shared, Some((sequence, layer)));
        if let Some((PostedRead { landings, submitted }, grants)) = read {
            // The tier map's unmappings, a ready record's reclaim among
            // them, were stored as each claim took its record, before any
            // landing starts: no step after the parked one resolves an
            // unmapped expert to a record a landing writes, however soon
            // the landing answers.
            let (mut posted, mut failed) = (Vec::new(), Vec::new());
            for (expert, record, posting) in landings {
                match posting {
                    Ok(posting) => posted.push(Landing { expert, record, posting, rows: rows_of(expert), answer: answer_of(expert) }),
                    Err(reason) => failed.push((expert, record, reason)),
                }
            }
            let reading = posted.len();
            let timed = (reading == absent.len()).then_some((reading as u64 * record_bytes, submitted));
            prefetch::account(&posted.iter().map(|landing| &landing.posting).collect::<Vec<_>>(), naming, timed, shared);
            let mut unclaimed = Unclaimed { at, naming, landings: Vec::new(), measured: Landings::new(layer, reading) };
            let mut claimed = Vec::new();
            for (landing, grant) in posted.into_iter().zip(grants) {
                match grant {
                    Some(grant) => claimed.push((landing, grant)),
                    None => unclaimed.landings.push(landing),
                }
            }
            if !claimed.is_empty() {
                land(core, prefetch, shared, &unclaimed, claimed);
            }
            if !unclaimed.landings.is_empty() {
                self.unclaimed.push(unclaimed);
            }
            // The reads never made: as failed reads, only the rows that
            // named their experts fail, and their waits are answered with
            // none, so the rest of the step serves.
            for (expert, record, reason) in failed {
                give_up(core, prefetch, shared, (layer, expert), record, None);
                shared.steps.fail_request_rows(sequence, layer, &rows_of(expert), reason);
                answer_of(expert).publish(None);
            }
        }
        let mut waits = false;
        for (expert, plan) in plans {
            match plan {
                Plan::Posted => continue,
                Plan::Unread(Unread::Kept(tier)) => {
                    answer_of(expert).publish(Some(tier));
                    continue;
                }
                // Its landing in flight, or its read, answers it as the
                // watcher resumes it (`Self::resume`).
                Plan::Unread(Unread::Reading) => {}
                Plan::Unread(Unread::Waits) => waits = true,
            }
            self.waiting.push(Waiting { at, expert, answer: answer_of(expert), rows: rows_of(expert), named: started, record: false });
        }
        // What the look could not read (staging an earlier request's
        // landings held until residency's advance learned their end) is
        // read now, its records free since.
        if waits {
            self.resume(Serving { core, prefetch, ledger, shared });
        }
        // Off the parked request's critical path (landings, answers and
        // reads are now in flight): prepare victims for subsequent requests.
        if has_read {
            core.directory.prepare_demand(stack, 2 * width as usize, sequence);
        }
    }
}

/// Join landings `claimed` of `unclaimed`'s reads, each with its record,
/// to its read (`Prefetch::demand`): on the device where the bank places,
/// else on the host.
fn land(core: &Core, prefetch: &mut Prefetch, shared: &Arc<Shared>, unclaimed: &Unclaimed, claimed: Vec<(Landing, Grant)>) {
    let Unclaimed { at, naming, measured, .. } = unclaimed;
    for (Landing { expert, record, posting, rows, answer }, grant) in claimed {
        let named = Named { expert, posting, staged: record, grant, rows, answer };
        prefetch.demand(core, named, *naming, at.point, measured, shared);
    }
}
