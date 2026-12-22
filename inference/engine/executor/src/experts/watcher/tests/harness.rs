pub(super) use super::super::*;
pub(super) use super::super::steps::{FailedRows, StepFailure};
pub(super) use super::super::telemetry::{GroupFacts, LayerFacts};
pub(super) use crate::experts::exchange::Answer;
pub(super) use crate::experts::{ExchangeTable, Words};
pub(super) use crate::experts::conveyor::{Carrier, LentPool, Lending};
pub(super) use crate::experts::landing::{LandingList, TierTensor};
pub(super) use crate::experts::ListBounds;
pub(super) use crate::experts::map::{LandingMap, MapView, StampedMap};
pub(super) use crate::experts::source::{ExpertSource, Outcome, Read, Records, Ticket};
pub(super) use crate::operation::LaunchWork;
pub(super) use crate::planning::{Placer, RegionWords};
pub(super) use magnitude_kernels::constants;
pub(super) use seismic::{BackendName, Element, Tensor};
pub(super) use std::time::{Duration, Instant};

/// A file request's choice `choice`'s word: the route's request.
pub(super) fn choice_word(choice: u64) -> u64 {
    magnitude_kernels::constants::FILE_ENTRY(choice) + constants::FILE_CHOICE
}

/// A file request's choice `choice`'s record word: the host's answer.
pub(super) fn record_word(choice: u64) -> u64 {
    magnitude_kernels::constants::FILE_ENTRY(choice) + constants::FILE_RECORD
}

pub(super) const EXPERTS: usize = 8;

/// Bytes of one expert's record of each routed tensor.
pub(super) const RECORD: u64 = 16;

/// The tests' decode request: one record of one stored range a choice.
fn urgent() -> seismic_io::Urgent {
    seismic_io::Urgent { parts: vec![RECORD], records: 1 }
}

pub(super) const STAGING: u32 = 4;

/// The host tier records of a harness of [`STAGING`] staging records: its
/// reserve (the staging records) and as many again, which the tier keeps.
pub(super) const TIER: u32 = 2 * STAGING;

/// The harness's chain places.
pub(super) const PLACES: u64 = 2;

pub(super) const WORDS: RegionWords = RegionWords {
    choices: 4,
    rounds: 4,
    flight: crate::FlightDepth::PIPELINED.steps(PLACES),
    sites: crate::FlightDepth::PIPELINED.steps(1),
};

/// A scratch round's records.
pub(super) const ROUND_RECORDS: u64 = 2;

/// The lane of scratch round `index` of [`WORDS`].
pub(super) fn round(index: u64) -> u64 {
    assert!(index < WORDS.rounds, "a round of the table");
    constants::ROUND_LANE(index)
}

/// The last round's lane, whose answer is the request's verdict.
fn last_round() -> u64 {
    round(WORDS.rounds - 1)
}

/// `slots`' table of the exchange on the CPU device, beating with `steps`'
/// pulse.
fn cpu_slots(table: magnitude_kernels::SlotTable, steps: &Steps) -> ExchangeTable {
    ExchangeTable::new(Words::aligned_cpu_tensor(&cpu(), table.words()), table, steps.pulse()).unwrap()
}

/// Spin until lane `lane` of `step`'s slot of `slots` is answered, by the
/// step or its failure.
pub(super) fn until_answered(slots: &ExchangeTable, step: Step, lane: u64) -> Answer {
    awaited(&format!("step {step}'s lane {lane} answered"), || slots.answer_of(step, lane))
}

/// A watcher over one layer of `EXPERTS` experts in a group of `records`
/// records beside its host tier, decode requests of 4 choices, scratch
/// rounds of 2 records, and a model file holding `stored` experts of each
/// routed tensor; with the words a test plays the device through.
pub(in crate::experts) struct Harness {
    pub(in crate::experts) watcher: Watcher,
    /// Each layer's decode landing list, where the bank places (the
    /// watcher's own, which the harness plays the device's landing launch
    /// over).
    pub(super) landing: Vec<Option<Arc<LandingList>>>,
    /// Each layer's round landing lists, read over the watcher's words.
    round_lists: Vec<Vec<LandingList>>,
    /// The first layer's words, and every layer's: map, file and scratch
    /// tables, rings, routing records, policy words and front ring.
    pub(super) layer: LayerWords,
    pub(super) layers: Vec<LayerWords>,
    /// Each layer's group reads (`[records, places, EXPERTS]`).
    pub(super) reads: Vec<Words>,
    /// The group's commits.
    commits: Words,
    /// The first chain place's scratch flags.
    pub(super) flags: Words,
    /// Each layer's tier list: a request's experts the host tier keeps
    /// whole, which the device's tier copy reads (the harness plays it at
    /// round 0).
    pub(super) tiered: Vec<Words>,
    /// Each layer's seed list.
    pub(super) seeds: Vec<Words>,
    /// Each layer's per-window pass routing table (`[windows][EXPERTS]`).
    pub(super) windows: Vec<Vec<Words>>,
    pub(super) window_slots: usize,
    pub(super) window_count: u64,
    pub(super) window_rounds: u64,
    /// The second chain place's scratch flags (the first's are `load.0`).
    pub(super) second: Words,
    /// Each layer's routing keys (`Layer::keys`), written by `route_sourced`
    /// so `KeyRecords::read` reads the routed experts' keys rather than zeros.
    keys: Vec<Words>,
    staging: Tensor,
    conveyor: Tensor,
    /// The conveyor's records of each tensor.
    conveyor_records: u64,
    pub(super) staging_records: u32,
    pub(super) file: std::path::PathBuf,
    /// What the device shares with the host tier.
    pub(super) host: HostWords,
    /// Each tensor's experts as the device's pass reads them, every
    /// layer's in turn: slot `e` its expert `e`, which the tier copy plays
    /// into.
    pub(super) scratch: Vec<Tensor>,
    /// The device's transfer queue promotions copy by.
    pub(super) copies: crate::experts::copies::Copies,
    /// The first bank record the seed list names records from
    /// (`ExpertBankPlan::seeded_from`): past the lent ones, the bank's
    /// beside a host tier, the one store's where the host places.
    seeded_from: usize,
    /// Its share of the read engine's pool, none where its test holds the
    /// pool alone ([`alone`]).
    _pool: Option<std::sync::RwLockReadGuard<'static, ()>>,
    /// The watchdog's report, once it trips: after the watcher, so it
    /// drops once the watchdog stopped.
    trip: Tripped,
}

/// A harness's watchdog report, once it trips, which the test that expects
/// it takes ([`Harness::tripped`]). One no test took is its test's failure
/// (a wait the host left unanswered past its bound, or a kernel's
/// violation), checked as it drops: after the watcher, whose watchdog then
/// trips no more.
struct Tripped(Arc<Mutex<Option<String>>>);

impl Tripped {
    fn take(&self) -> Option<String> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
    }
}

impl Drop for Tripped {
    fn drop(&mut self) {
        if let Some(report) = self.take().filter(|_| !std::thread::panicking()) {
            panic!("the exchange's watchdog tripped:\n{report}");
        }
    }
}

/// The read engine's pool is the process's one
/// (`seismic_io`): reads a test queues ahead in it
/// ([`Ahead`]) delay every other harness's demand reads, whose times refit
/// that harness's read line and so the price its hints are admitted by
/// (`telemetry::pays`). A test that queues reads ahead holds the pool
/// alone; every other harness shares it.
static POOL: std::sync::RwLock<()> = std::sync::RwLock::new(());

thread_local! {
    /// Whether this thread's test holds [`POOL`] alone.
    static ALONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`POOL`] held alone by this thread's test, until dropped.
pub(super) struct Alone {
    _pool: std::sync::RwLockWriteGuard<'static, ()>,
}

/// Hold the read engine's pool alone for this test ([`POOL`]): taken before
/// its harness, which then shares nothing.
pub(super) fn alone() -> Alone {
    let pool = POOL.write().unwrap_or_else(std::sync::PoisonError::into_inner);
    ALONE.set(true);
    Alone { _pool: pool }
}

impl Drop for Alone {
    fn drop(&mut self) {
        ALONE.set(false);
    }
}

/// The host tier's records and words the harness plays the device
/// through: each routed tensor's tier records, each layer's tier map, and
/// each routed tensor's bank records, which promotions copy into.
pub(super) struct HostWords {
    /// Each routed tensor's tier records, one host-shared row a record,
    /// which the host addresses only through views of each.
    tier: Vec<Tensor>,
    pub(super) maps: Vec<Words>,
    bank: Arc<BankRows>,
}

impl HostWords {
    /// Each routed tensor's first `records` tier records as the host
    /// addresses them: a view of each record of its own, as a tier's are.
    pub(super) fn views(&self, records: u32) -> Vec<Records> {
        self.tier.iter().map(|tensor| Records::new(rows(tensor, u64::from(records)), RECORD).unwrap()).collect()
    }

    /// Each routed tensor's first `records` bank records as the host
    /// addresses them on demand.
    pub(super) fn bank_views(&self, records: u64) -> Vec<Records> {
        self.bank.0.iter().map(|tensor| Records::new(rows(tensor, records), RECORD).unwrap()).collect()
    }
}

/// `tensor`'s first `count` rows, each a view of its own.
fn rows(tensor: &Tensor, count: u64) -> Vec<Option<Tensor>> {
    (0..count).map(|row| Some(tensor.slice_leading(row, row + 1).unwrap())).collect()
}

/// Each routed tensor's bank records, one host-shared row a record of the
/// bank's one group: what promotions copy into, a record at a time.
struct BankRows(Vec<Tensor>);

type LayerWords = (MapView, ExchangeTable, ExchangeTable, (), Words, Words, Words);

impl Drop for Harness {
    fn drop(&mut self) {
        std::fs::remove_file(&self.file).unwrap();
    }
}

pub(super) fn harness(name: &str, stored: usize, records: u64) -> Harness {
    layered(name, stored, records, 1, STAGING)
}

/// [`harness`] of `layers` layers, one group, `staging_records` staging
/// records and twice as many tier records, short of every expert of its
/// layers: a tier its misses and hints fill.
pub(super) fn layered(
    name: &str,
    stored: usize,
    records: u64,
    layers: usize,
    staging_records: u32,
) -> Harness {
    layered_over(name, stored, records, layers, staging_records, DECODE)
}

/// [`layered`] conveying over `conveying`.
pub(super) fn layered_over(
    name: &str,
    stored: usize,
    records: u64,
    layers: usize,
    staging_records: u32,
    conveying: Conveying,
) -> Harness {
    let tier = (2 * staging_records).min((EXPERTS * layers) as u32 - 1);
    lending(name, stored, records, layers, staging_records, conveying, tier, Placer::Tier, false)
}

/// [`harness`] that serves prompt groups.
pub(super) fn prompted(name: &str, stored: usize, records: u64) -> Harness {
    layered_over(name, stored, records, 1, STAGING, WHOLE)
}

/// [`hosted_layers`] that serves prompt groups.
pub(super) fn hosted_prompted(name: &str, records: u64, layers: usize, tier: u32) -> Harness {
    lending(name, EXPERTS, records, layers, STAGING, WHOLE, tier, Placer::Tier, false)
}

/// [`harness`] of one layer beside a host tier of `tier` records.
pub(super) fn hosted(name: &str, records: u64, tier: u32) -> Harness {
    hosted_layers(name, records, 1, tier)
}

/// [`hosted`] with a [`crate::experts::mirror::DeviceTableMirror`] attached to
/// the watcher's `policy` tables so tests can verify discrete-VRAM policy sync.
pub(super) fn hosted_mirrored(name: &str, records: u64, tier: u32) -> Harness {
    lending_windowed_passes_with_stacks_and_transport_and_mirror(
        name,
        EXPERTS,
        records,
        1,
        1,
        STAGING,
        DECODE,
        tier,
        Placer::Tier,
        false,
        0,
        false,
        PLACES as usize,
        PLACES as usize,
        None,
        true,
    )
}

/// [`hosted`] of `layers` layers, one group.
pub(super) fn hosted_layers(name: &str, records: u64, layers: usize, tier: u32) -> Harness {
    lending(name, EXPERTS, records, layers, STAGING, DECODE, tier, Placer::Tier, false)
}

/// [`hosted`] whose watcher promotes what its ranking keeps into the bank
/// (`promotions`); every other harness's tier serves its misses alone, so
/// what it holds is what its steps place.
pub(super) fn promoting(name: &str, records: u64, tier: u32) -> Harness {
    lending(name, EXPERTS, records, 1, STAGING, DECODE, tier, Placer::Tier, true)
}

/// A harness's conveyor of `conveyed` records of each form, which the host
/// reads into and the rounds convert from, lying on its group's bottom `lent`
/// records of `bytes` each, beneath the tier the test sizes.
#[derive(Clone, Copy)]
pub(super) struct Conveying {
    pub(super) conveyed: u64,
    pub(super) lent: usize,
    pub(super) bytes: u64,
    /// Whether the host addresses the scratch, as on unified memory: its
    /// slots no pass reads carry experts too (`Scratch::lendable_slot`).
    pub(super) scratch: bool,
}

impl Conveying {
    /// A conveyor record on each lent record.
    pub(super) const fn of(conveyed: u64) -> Self {
        Self { conveyed, lent: conveyed as usize, bytes: RECORD, scratch: false }
    }

    /// The conveyor, the host addressing the scratch.
    pub(super) const fn lending_scratch(self) -> Self {
        Self { scratch: true, ..self }
    }
}

/// A conveyor of a record of every expert.
pub(super) const WHOLE: Conveying = Conveying::of(EXPERTS as u64);

/// What a harness that serves no prompt group holds: no lent record, so its
/// tier is exactly what the test sizes.
pub(super) const DECODE: Conveying = Conveying { conveyed: 1, lent: 0, bytes: RECORD, scratch: false };

/// The CPU device the harness's words and records live on.
pub(super) fn cpu() -> seismic::Device {
    crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap()
}

/// `count` words on `device`, each `initial`.
pub(super) fn cpu_words(device: &seismic::Device, count: u64, initial: i32) -> Words {
    Words::on_cpu(device, count, initial)
}

/// [`layered`], its conveyor carried as `conveying` says, beside a host
/// tier of `tier` records; lent records each of `bytes` bytes as the
/// conveyor's records lie on them: conveyor record `e` of each pool lies
/// on lent record `e · RECORD / bytes`. Beside a host tier its watcher
/// promotes into the bank where `promotes` says.
#[allow(clippy::too_many_arguments)]
pub(super) fn lending(
    name: &str,
    stored: usize,
    records: u64,
    layers: usize,
    staging_records: u32,
    conveying: Conveying,
    tier: u32,
    placer: Placer,
    promotes: bool,
) -> Harness {
    lending_bank(name, stored, records, layers, staging_records, conveying, tier, placer, promotes, 0, false)
}

/// [`lending`], beside a host tier the scratch's lender lending a prompt
/// group its bank's bottom `bank_lent` records (the fixture's scratch tier
/// still lies apart, so only their claims are played); its bank imported
/// `whole` (each expert at its home) where that says.
#[allow(clippy::too_many_arguments)]
pub(super) fn lending_bank(
    name: &str,
    stored: usize,
    records: u64,
    layers: usize,
    staging_records: u32,
    conveying: Conveying,
    tier: u32,
    placer: Placer,
    promotes: bool,
    bank_lent: usize,
    whole: bool,
) -> Harness {
    lending_windowed(name, stored, records, layers, staging_records, conveying, tier, placer, promotes, bank_lent, whole, EXPERTS)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lending_windowed(
    name: &str,
    stored: usize,
    records: u64,
    layers: usize,
    staging_records: u32,
    conveying: Conveying,
    tier: u32,
    placer: Placer,
    promotes: bool,
    bank_lent: usize,
    whole: bool,
    window_slots: usize,
) -> Harness {
    lending_windowed_passes(
        name,
        stored,
        records,
        layers,
        staging_records,
        conveying,
        tier,
        placer,
        promotes,
        bank_lent,
        whole,
        window_slots,
        PLACES as usize,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lending_windowed_passes(
    name: &str,
    stored: usize,
    records: u64,
    layers: usize,
    staging_records: u32,
    conveying: Conveying,
    tier: u32,
    placer: Placer,
    promotes: bool,
    bank_lent: usize,
    whole: bool,
    window_slots: usize,
    pass_launches: usize,
) -> Harness {
    lending_windowed_passes_with_stacks(
        name,
        stored,
        records,
        layers,
        layers,
        staging_records,
        conveying,
        tier,
        placer,
        promotes,
        bank_lent,
        whole,
        window_slots,
        pass_launches,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lending_windowed_passes_with_stacks(
    name: &str,
    stored: usize,
    records: u64,
    layers: usize,
    stacks: usize,
    staging_records: u32,
    conveying: Conveying,
    tier: u32,
    placer: Placer,
    promotes: bool,
    bank_lent: usize,
    whole: bool,
    window_slots: usize,
    pass_launches: usize,
) -> Harness {
    lending_windowed_passes_with_stacks_and_transport(
        name,
        stored,
        records,
        layers,
        stacks,
        staging_records,
        conveying,
        tier,
        placer,
        promotes,
        bank_lent,
        whole,
        window_slots,
        pass_launches,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::experts) fn decode_watcher_with_transport(
    name: &str,
    transport: Arc<crate::experts::transport::ExpertTransport>,
) -> Harness {
    lending_windowed_passes_with_stacks_and_transport(
        name,
        EXPERTS,
        EXPERTS as u64,
        1,
        1,
        3 * STAGING,
        DECODE,
        EXPERTS as u32 * 2,
        Placer::Tier,
        false,
        0,
        false,
        EXPERTS,
        1,
        Some(transport),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lending_windowed_passes_with_stacks_and_transport(
    name: &str,
    stored: usize,
    records: u64,
    layers: usize,
    stacks: usize,
    staging_records: u32,
    conveying: Conveying,
    tier: u32,
    placer: Placer,
    promotes: bool,
    bank_lent: usize,
    whole: bool,
    window_slots: usize,
    pass_launches: usize,
    transport_override: Option<Arc<crate::experts::transport::ExpertTransport>>,
) -> Harness {
    lending_windowed_passes_with_stacks_and_transport_and_mirror(
        name,
        stored,
        records,
        layers,
        stacks,
        staging_records,
        conveying,
        tier,
        placer,
        promotes,
        bank_lent,
        whole,
        window_slots,
        pass_launches,
        transport_override,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn lending_windowed_passes_with_stacks_and_transport_and_mirror(
    name: &str,
    stored: usize,
    records: u64,
    layers: usize,
    stacks: usize,
    staging_records: u32,
    conveying: Conveying,
    tier: u32,
    placer: Placer,
    promotes: bool,
    bank_lent: usize,
    whole: bool,
    window_slots: usize,
    pass_launches: usize,
    transport_override: Option<Arc<crate::experts::transport::ExpertTransport>>,
    attach_mirror: bool,
) -> Harness {
    let layer_window = EXPERTS.min(window_slots);
    let window_count = EXPERTS.div_ceil(window_slots) as u64;
    let window_rounds = (window_slots as u64).div_ceil(ROUND_RECORDS);
    assert_eq!(window_count * window_rounds, WORDS.rounds, "window lanes match WORDS.rounds");
    let device = cpu();
    let words = |count: u64, initial| cpu_words(&device, count, initial);
    let charges = seismic::Charges::tally(&device);
    let file =
        std::env::temp_dir().join(format!("expert-watcher-{name}-{}", std::process::id()));
    // Tensor `kind`'s expert `e` holds bytes 100 kind + e.
    let bytes = (0..3)
        .flat_map(|kind| {
            (0..stored).flat_map(move |expert| [(100 * kind + expert) as u8; RECORD as usize])
        })
        .collect::<Vec<_>>();
    std::fs::write(&file, bytes).unwrap();
    let staging =
        Tensor::shared(&charges, Element::i32(), &[u64::from(staging_records) * 3 * 4]).unwrap();
    let stored_tensor = |kind: usize| StoredTensor {
        parts: vec![StoredPart { file: 0, base: kind as u64 * stored as u64 * RECORD, pitch: RECORD, bytes: RECORD }],
        pool: kind,
    };
    // The steps, under whose lock every map entry is written, and whose
    // pulse every table beats with: driven, as the harness plays the
    // device, so no beat comes late but a test's.
    let steps = Arc::new(Steps::new(crate::FlightDepth::PIPELINED, PLACES, crate::experts::exchange::Pulse::driven()));
    // Every layer reads the same experts; layer `l` hints the streamed
    // layers after it, a ring row a lead (`ExpertBankPlan::ahead`).
    // Each layer's map's one writer: the bank's records beside a host tier,
    // the one store's landing map where the host places.
    let mut maps = (0..stacks).map(|_| StampedMap::new(words(EXPERTS as u64 * constants::MAP_WORDS, 0))).collect::<Vec<_>>();
    let all = (0..layers)
        .map(|index| {
            (
                maps[index % stacks].view().clone(),
                cpu_slots(WORDS.file(), &steps),
                cpu_slots(WORDS.scratch(), &steps),
                (),
                words(WORDS.flight * WORDS.routing_words(), 0),
                words(constants::POLICY_WORDS, 0),
                words(WORDS.ring_words(), 0),
            )
        })
        .collect::<Vec<_>>();
    let layer = all[0].clone();
    // Each layer's group reads, of both chain places.
    let reads = (0..layers)
        .map(|_| words(crate::FlightDepth::PIPELINED.steps(PLACES) * EXPERTS as u64, 0))
        .collect::<Vec<_>>();
    let second = words(EXPERTS as u64, 0);
    // The records the conveyor's lending lends it, the host tier's (or the
    // one store's) bottom ones beneath the `tier` the test sizes: conveyor
    // record `e` lies on lent record `e · RECORD / bytes`.
    let Conveying { conveyed: conveyor_records, lent, bytes, scratch: addressed } = conveying;
    let tier = tier + lent as u32;
    // The slots the test sizes: the bank's records (its scratch lies apart,
    // the fixture's scratch tier).
    let slots = records as usize / stacks;
    // Its commits span the records seeds lie in: where the host places, the
    // one store's.
    let bank_records = match placer { Placer::Tier => records, Placer::Bank => u64::from(tier).max(records) };
    let commits = words(bank_records, 0);
    // The host tier: each tensor's tier records, a row for every expert of
    // every layer or its records if more (the most a tier grows to), in the
    // bank's resident form, which here is the stored one; each layer's tier
    // map, none kept; and each tensor's bank records.
    let extent = u64::from(tier).max(EXPERTS as u64 * stacks as u64);
    let shared_rows = |records: u64| Tensor::shared(&charges, Element::i32(), &[records, RECORD / 4]).unwrap();
    let host = HostWords {
        tier: (0..3).map(|_| shared_rows(extent)).collect(),
        maps: (0..stacks).map(|_| words(EXPERTS as u64, -1)).collect(),
        bank: Arc::new(BankRows((0..3).map(|_| shared_rows(records)).collect())),
    };
    // Beside a host tier, what promotions copy with: the device's transfers
    // (the CPU's, complete as queued), from each tensor's tier records into
    // its bank records, wired to the same `ExpertTransport` so `Copies::watch`
    // transitions registered hints to `Landed` before `LinkMover::settle`.
    let transport = transport_override.unwrap_or_else(crate::experts::transport::ExpertTransport::new_registry_only);
    let copies = crate::experts::copies::Copies::with_transport(
        seismic::Transfer::new(&device).unwrap(),
        steps.events().clone(),
        Arc::downgrade(&transport),
    );
    let copier = (placer == Placer::Tier && promotes).then(|| super::Copier { copies: copies.clone() });
    let tier_tensors = host
        .views(tier)
        .into_iter()
        .map(|records| TierTensor::new(records, Element::i32(), Element::i32(), [1, RECORD / 4], RECORD).unwrap())
        .collect::<Vec<_>>();
    let flags = words(EXPERTS as u64, 0);
    // Each layer's round landing lists, whose entries name conveyor records
    // or, where the host addresses the scratch, its slots, into slots.
    let round_bounds = ListBounds {
        from: conveyor_records,
        to: layer_window as u64,
        lent: if addressed { layer_window as u64 } else { 0 },
    };
    let round_words = (0..layers)
        .map(|_| (0..WORDS.rounds).map(|_| words(magnitude_kernels::constants::LANDING_ENTRY(ROUND_RECORDS), 0)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let lists = || (0..layers).map(|_| words(magnitude_kernels::constants::LIST_ENTRY(window_slots as u64), 0)).collect::<Vec<_>>();
    let (tiered, seeds) = (lists(), lists());
    let layer_windows = (0..layers)
        .map(|_| {
            (0..window_count)
                .map(|w| words(EXPERTS as u64, if w == 0 { -2 } else { -1 }))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    // Each tensor's conveyor: the bytes of the lent records it lies on,
    // which the harness addresses apart from the tier's.
    let conveyor = Tensor::shared(&charges, Element::i32(), &[conveyor_records * 3 * 4]).unwrap();
    let view = |tensor: &Tensor, kind: u64, records: u64| {
        let view = tensor
            .region(Element::i32(), &[records, RECORD / 4], kind * records * RECORD)
            .unwrap();
        Records::rows(&view, RECORD, records).unwrap()
    };
    let pools = (0..3)
        .map(|kind| Pool {
            staging: view(&staging, kind, u64::from(staging_records)),
        })
        .collect::<Vec<_>>();
    let conveyed = || (0..3).map(|kind| view(&conveyor, kind, conveyor_records)).collect::<Vec<_>>();
    let lending = |bytes, pools: &[Records]| Lending {
        group: 0,
        pools: pools
            .iter()
            .map(|pool| LentPool { record: bytes, offset: 0, conveyor: pool.bytes() })
            .collect(),
        scratch: Vec::new(),
        seeded_from: None,
    };
    // Each tensor's experts as the device's pass reads them, by window slot:
    // the scratch slots the harness's tier copy plays into.
    let scratch = (0..3).map(|_| Tensor::shared(&charges, Element::i32(), &[window_slots as u64, RECORD / 4]).unwrap()).collect::<Vec<_>>();
    let conveyors = conveyed();
    let carrier = Carrier {
        records: conveyor_records as usize,
        slots: if addressed { window_slots } else { 0 },
        lending: lending(bytes, &conveyors),
        pools: conveyors,
    };
    // Who places, with the maps each placement writes: beside a host tier
    // the bank's records write their maps and the host records the tier's,
    // the lender lending its bank records; where the host lands into the one
    // store, its host records write the map.
    let placement = match placer {
        Placer::Tier => crate::experts::directory::Placement::Tier {
            bank_maps: std::mem::take(&mut maps),
            tier_maps: host.maps.iter().map(|words| LandingMap::tier(words.clone(), steps.clone())).collect(),
            lent: (0, bank_lent),
            stage_slots: vec![0],
        },
        Placer::Bank => crate::experts::directory::Placement::Bank {
            landing_maps: std::mem::take(&mut maps)
                .into_iter()
                .map(|map| LandingMap::Bank { map: Arc::new(map), steps: steps.clone() })
                .collect(),
        },
    };
    // Each layer's decode landing list, where the bank places: staging
    // records into bank records.
    let landing = all
        .iter()
        .map(|_| {
            (placer == Placer::Bank).then(|| {
                let bounds = ListBounds { from: u64::from(staging_records), to: bank_records, lent: 0 };
                Arc::new(LandingList::new(words(magnitude_kernels::constants::LANDING_ENTRY(WORDS.choices), 0), bounds))
            })
        })
        .collect::<Vec<_>>();
    // A hung test reports every owner and every thread's stack on SIGUSR1.
    crate::diagnostics::install();
    // The watchdog hands its report to the harness, not ending the test
    // process: the test that expects it takes it, and any other fails.
    let trip = Arc::new(Mutex::new(None));
    let tripped = trip.clone();
    let layer_keys = (0..layers).map(|_| words(WORDS.flight * constants::VERIFY_ROWS * EXPERTS as u64, 0)).collect::<Vec<_>>();
    let watcher = Watcher::start_with_bounds(
        WatcherParts {
        footprints: Vec::new(),
        layers: all
            .iter()
            .enumerate()
            .map(|(index, layer)| Layer {
                group: 0,
                stack: index % stacks,
                next_visit: (index + stacks < layers).then_some(index + stacks),
                draft: false,
                direct_tier: false,
                experts: EXPERTS,
                layer_window,
                map: layer.0.clone(),
                file: layer.1.clone(),
                scratch: layer.2.clone(),
                routing: layer.4.clone(),
                keys: layer_keys[index].clone(),
                policy: layer.5.clone(),
                front: layer.6.clone(),
                site: None,
                stored: (0..3).map(stored_tensor).collect(),
                slots: addressed.then(|| scratch.iter().map(|slots| Records::rows(slots, RECORD, layer_window as u64).unwrap()).collect()),
                scratch_tensors: None,
                scratch_form: vec![0; 3],
                landing: landing[index].clone(),
                rounds: round_words[index].iter().map(|words| LandingList::new(words.clone(), round_bounds)).collect(),
                lists: ListRecords {
                    bank: bank_records,
                    // `BankBinding::tier`: the one store has no tier to copy from.
                    tier: match placer {
                        Placer::Tier => extent,
                        Placer::Bank => 0,
                    },
                },
                tiered: tiered[index].clone(),
                seeds: seeds[index].clone(),
                windows: layer_windows[index].clone(),
            })
            .collect(),
        group_reads: reads.iter().map(|reads| PlacedLayerWords { group_reads: reads.clone(), stride: EXPERTS }).collect(),
        groups: vec![Group {
            commits: commits.clone(),
            tier: Some(tier_tensors),
            bank: match placer {
                Placer::Tier => host.bank_views(records),
                Placer::Bank => Vec::new(),
            },
            records: match placer {
                Placer::Tier => records as usize,
                Placer::Bank => 0,
            },
        }],
        load: LoadWords { flags: vec![flags.clone(), second.clone()] },
        pools,
        extents: Extents {
            widest: EXPERTS,
            windows: window_count,
            window_rounds,
            pass_launches,
            round_records: ROUND_RECORDS as usize,
            words: WORDS,
            // One choice a row.
            selected: 1,
            decode_rows: 1,
            demand: WORDS.choices as usize,
            placer,
            tier_copy_dma: false,
            recording: false,
        },
        slots: Arc::new(std::sync::atomic::AtomicU64::new(slots as u64)),
        target_vram_slots: None,
        host_slots: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        whole,
        staging: staging_records,
        host: crate::experts::directory::HostTier { records: vec![tier], lent: vec![lent as u32], reserve: staging_records as usize, placement },
        carrier,
        source: ExpertSource::open(std::slice::from_ref(&file), &urgent()).unwrap(),
        // The landings' executor, of no site layer.
        compute: crate::experts::HostCompute::start(Vec::new(), &crate::experts::ComputeThreads::unplaced(vec![vec![0, 1]])).unwrap(),
        copier,
        steps,
        spans: false,
        // Its bound is its own reads' line, as a plan priced on no figures.
        line: None,
        transport,
        prefill_converter: None,
        mirror: attach_mirror.then(|| {
            let policy_host: Vec<_> = all.iter().map(|layer| layer.5.tensor().clone()).collect();
            let policy_dev: Vec<_> = policy_host
                .iter()
                .map(|host| seismic::Tensor::mirrored(&charges, host).unwrap())
                .collect();
            let policy_dirty = (0..policy_host.len())
                .map(|_| std::sync::atomic::AtomicBool::new(true))
                .collect();
            crate::experts::mirror::DeviceTableMirror::from_parts(
                &charges,
                policy_host,
                policy_dev,
                policy_dirty,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
            .unwrap()
        }),
        trip: Box::new(move |report: String| *tripped.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(report)),
    }, Box::new(|| crate::experts::exchange::Bounds {
        // Synthetic 48-byte fixture reads complete in nanoseconds from page
        // cache, which would derive a ~30µs wall-clock bound far below OS
        // thread-scheduling latency under concurrent test load.
        lane: crate::experts::exchange::Bound { limit: Duration::from_secs(2), derivation: "synthetic 48-byte test fixture".into() },
        volumes: crate::watched::VolumeBound(None),
    }))
    .unwrap();
    // Its steps compute nothing: every read ahead is admitted.
    watcher.shared().telemetry.admit_at(0.);
    // Its promotions copy at a measured transfer queue's line, as a
    // discrete load's do: one record at a time, its latency none.
    let transfer = magnitude_cost_model::ReadLine::new(0., 1e-10).unwrap();
    watcher.shared().price_copy(&crate::assessment::TierCopyCosts { blocks: 1, whole_seconds: 1e-3, stall_share: 0., transfer, back: transfer, concurrent_host_byte_seconds: None, concurrent_dma_byte_seconds: None, routed_zerocopy_byte_seconds: None });
    {
        let mut state = residency::lock(&watcher.state);
        for stack in 0..stacks {
            state.core.directory.price_copies(stack, Some(0.));
        }
    }
    Harness {
        _pool: (!ALONE.get()).then(|| POOL.read().unwrap_or_else(std::sync::PoisonError::into_inner)),
        watcher,
        landing,
        round_lists: round_words.into_iter().map(|lists| lists.into_iter().map(|words| LandingList::new(words, round_bounds)).collect()).collect(),
        flags,
        layer,
        layers: all,
        reads,
        commits,
        tiered,
        seeds,
        windows: layer_windows,
        window_slots,
        window_count,
        window_rounds,
        second,
        keys: layer_keys,
        staging,
        conveyor,
        conveyor_records,
        staging_records,
        file,
        host,
        scratch,
        copies,
        seeded_from: match placer {
            Placer::Tier => bank_lent,
            Placer::Bank => lent,
        },
        trip: Tripped(trip),
    }
}

/// Spin until `word` of `words` holds `value`.
pub(super) fn until(words: &Words, word: usize, value: i32) {
    eventually(&format!("word {word} holding {value}"), || words.load(word) == value);
}

/// Spin until `check` holds, `what` naming it ([`awaited`]).
pub(super) fn eventually(what: &str, check: impl Fn() -> bool) {
    awaited(what, || check().then_some(()))
}

/// How long a wait goes between notes of what it still awaits.
const NOTED: Duration = Duration::from_secs(10);

/// How long a wait may go unmet before its test fails naming it: a wait is a
/// poll of state the watcher publishes within milliseconds, so one unmet for
/// this long is a hang, which would otherwise hold the read engine's pool
/// (`POOL`) shared and starve every test that needs it alone.
const HANG: Duration = Duration::from_secs(60);

/// Spin until `ready` gives a value, `what` naming it. A wait unmet past
/// each [`NOTED`] notes what it awaits, and past [`HANG`] fails its test
/// naming it, so a hang reports itself in a minute.
pub(super) fn awaited<T>(what: &str, ready: impl Fn() -> Option<T>) -> T {
    let (began, mut noted) = (Instant::now(), Instant::now());
    loop {
        if let Some(value) = ready() {
            return value;
        }
        assert!(began.elapsed() < HANG, "hung for {HANG:?} awaiting: {what}");
        if noted.elapsed() >= NOTED {
            eprintln!("still awaiting: {what}");
            noted = Instant::now();
        }
        std::thread::yield_now();
    }
}

/// Begin a group of steps of `routes`, at least one, `scratch`-served
/// (`Shared::begin`): the steps, in sequence order. Its grouped steps are a
/// prompt's, its decode steps generation's.
pub(super) fn begin(shared: &Arc<Shared>, routes: &[StepRoute], scratch: bool) -> Result<Vec<ExpertStep>, String> {
    let work = |route: StepRoute| match route {
        StepRoute::Grouped => LaunchWork::Prompt,
        StepRoute::Decode | StepRoute::DraftDecode => LaunchWork::Generation,
    };
    let launches = routes.iter().map(|&route| (route, work(route))).collect::<Vec<_>>();
    begin_as(shared, &launches, scratch)
}

/// [`begin`] of steps each of its route and its work.
pub(super) fn begin_as(shared: &Arc<Shared>, launches: &[(StepRoute, LaunchWork)], scratch: bool) -> Result<Vec<ExpertStep>, String> {
    let (first, rest) = launches.split_first().expect("a group of steps");
    let mut chain = crate::programs::Chain::one(*first);
    rest.iter().for_each(|&launch| chain.push(launch));
    let steps = shared.begin(chain, |&(route, _)| route, |&(_, work)| work, || Ok(crate::experts::watcher::GroupServing::streamed(scratch))).map_err(|(error, _)| error)?.0;
    Ok(steps.into_iter().map(|(_, step)| step).collect())
}

/// Demand reads standing in the read engine's pool ahead of a test's until
/// it finishes them: one piece of a file each (its volume's due read), as
/// many at once as the pool can ever hold workers while the line stands, and
/// two more, into one record nothing reads. Each read is submitted again as it ends,
/// by the worker that ended it, before that worker takes another piece. So a read of the line not queued has its
/// piece on a worker, or its end runs on one, or the line's first
/// submissions are still being made on the test's thread: at most one more
/// than the workers. Two more always leave one queued, parked, on the
/// volume's link, however fast the volume or late a resubmission: a read
/// the test issues behind it at a lesser priority (a hint's) is
/// not taken until the test finishes the line ("Order and depth"), and one
/// at demand, or hastened to it, waits for the reads queued as it was
/// issued: at most the pool's workers and two pieces, never the line's
/// every resubmission. The pool grows as reads are submitted, by the most
/// pieces they have had queued or in flight at once, which no test
/// controls: however fast its workers drain a submission, it never holds
/// more for the line's device than the line's queue depth
/// (`seismic_io::Shape::queue_depth`), the depth every claim of the test's
/// on that volume reads at (`urgent`), or the workers it holds already
/// where those are more, so the line stands two reads longer than that; a
/// test that queues a line holds the pool alone (`alone`), so no other
/// claim deepens it or grows it for another device.
pub(super) struct Ahead {
    line: Arc<AheadLine>,
    path: std::path::PathBuf,
}

/// [`Ahead`]'s reads: every one's ticket, which keeps it queued, until the
/// line is done with (`done`), when a read ending submits no other.
struct AheadLine {
    source: ExpertSource,
    records: Mutex<Records>,
    done: std::sync::atomic::AtomicBool,
    tickets: Mutex<Vec<Ticket>>,
    /// The bytes each read reads: its volume's due read, one piece.
    bytes: u64,
    /// How long a read's end waits before it submits the read again.
    late: Duration,
    /// What a read's end waits at, on the worker that ended it, before it
    /// submits the read again: open unless the test holds the line.
    gate: Gate,
}

/// A line's gate: closed, every read's end holds its worker until the test
/// opens it, so no read the test issues behind the line is taken by a
/// worker before then, whatever the host's speed.
struct Gate {
    open: Mutex<bool>,
    opened: std::sync::Condvar,
}

impl Gate {
    fn new(open: bool) -> Self {
        Self { open: Mutex::new(open), opened: std::sync::Condvar::new() }
    }

    fn open(&self) {
        *self.open.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        self.opened.notify_all();
    }

    fn wait(&self) {
        let open = self.open.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        drop(self.opened.wait_while(open, |open| !*open).unwrap_or_else(std::sync::PoisonError::into_inner));
    }
}

impl AheadLine {
    fn tickets(&self) -> std::sync::MutexGuard<'_, Vec<Ticket>> {
        self.tickets.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Read the file, and again as that read ends, until the line is done
    /// with. A read that ended before its hook was registered runs the hook
    /// at once, on this thread: the next read is then submitted by this
    /// loop, not from inside the hook, so no line of reads ending as fast as
    /// they are submitted grows the stack.
    fn stand(self: &Arc<Self>) {
        use std::sync::atomic::{AtomicU8, Ordering};
        const REGISTERING: u8 = 0;
        const REGISTERED: u8 = 1;
        const ENDED: u8 = 2;
        while !self.done.load(Ordering::Acquire) {
            let read = Read::new(0, 0, self.bytes, &self.records.lock().unwrap(), 0, 0);
            let ticket = self.source.request(vec![read], seismic_io::Want::now()).unwrap();
            let (line, state) = (self.clone(), Arc::new(AtomicU8::new(REGISTERING)));
            let ending = state.clone();
            ticket.on_end(move |_, _| {
                // Ended while its hook was registered: the loop reads again.
                if ending.compare_exchange(REGISTERING, ENDED, Ordering::AcqRel, Ordering::Acquire).is_err() {
                    line.gate.wait();
                    std::thread::sleep(line.late);
                    line.stand();
                }
            });
            self.tickets().push(ticket);
            if state.compare_exchange(REGISTERING, REGISTERED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                return;
            }
        }
    }
}

impl Ahead {
    const FILE: u64 = 16 << 20;

    pub(super) fn queue(name: &str) -> Self {
        Self::resubmitting_after(name, Duration::ZERO)
    }

    /// [`Self::queue`], each read submitted again `late` after it ended.
    pub(super) fn resubmitting_after(name: &str, late: Duration) -> Self {
        Self::standing(name, late, true)
    }

    /// [`Self::queue`] held: every read's end of the line stops its worker
    /// until the line's end, so a read the test issues
    /// at demand behind it is not taken until then: the line holds more
    /// reads than the pool can ever hold workers, queued ahead of the
    /// test's, so each worker that ends one holds, and none takes another.
    pub(super) fn held(name: &str) -> Self {
        Self::standing(name, Duration::ZERO, false)
    }

    fn standing(name: &str, late: Duration, open: bool) -> Self {
        assert!(ALONE.get(), "a test queuing reads ahead holds the pool alone (`alone`)");
        let path = std::env::temp_dir().join(format!("expert-watcher-{name}-{}", std::process::id()));
        std::fs::write(&path, vec![0u8; Self::FILE as usize]).unwrap();
        let source = ExpertSource::open(std::slice::from_ref(&path), &urgent()).unwrap();
        let sink = Tensor::shared(&seismic::Charges::tally(&cpu()), Element::i32(), &[1, Self::FILE / 4]).unwrap();
        let records = Records::rows(&sink, Self::FILE, 1).unwrap();
        let shape = seismic_io::link_shape(&seismic_io::OpenFile::open(&path).unwrap(), Some(&urgent())).unwrap();
        let bytes = shape.due_read.min(Self::FILE);
        let line = Arc::new(AheadLine { source, records: Mutex::new(records), done: Default::default(), tickets: Mutex::default(), bytes, late, gate: Gate::new(open) });
        // The most workers the pool can hold while the line stands: those it
        // holds as the source's claim opened, or the link's queue depth.
        let depth = usize::try_from(shape.queue_depth()).expect("a link's queue depth is a count of pieces");
        let workers = seismic_io::read_workers().max(depth);
        for _ in 0..workers + 2 {
            line.stand();
        }
        Self { line, path }
    }

    /// A read of the line's file behind it, wanted as `want`, outside the
    /// line: the test's to observe and to end.
    pub(super) fn read(&self, want: seismic_io::Want) -> Ticket {
        let read = Read::new(0, 0, Self::FILE, &self.line.records.lock().unwrap(), 0, 0);
        self.line.source.request(vec![read], want).unwrap()
    }

    /// End the line: every read in it lands, and none follows it.
    pub(super) fn finish(self) {
        self.line.done.store(true, std::sync::atomic::Ordering::Release);
        self.line.gate.open();
        let tickets = std::mem::take(&mut *self.line.tickets());
        assert!(tickets.iter().all(|ticket| matches!(ticket.wait(), Outcome::Read)));
        std::fs::remove_file(&self.path).unwrap();
    }
}

impl Drop for Ahead {
    /// A test that failed before it finished the line leaves no read behind.
    fn drop(&mut self) {
        self.line.done.store(true, std::sync::atomic::Ordering::Release);
        self.line.gate.open();
        drop(std::mem::take(&mut *self.line.tickets()));
    }
}

impl Harness {
    /// Wait until nothing reads or lands into staging, every record free:
    /// a hint's read takes staging beyond a request's choices only as the
    /// ring is read, and a hint refused then is never read.
    pub(super) fn staging_free(&self) {
        let staging = || {
            let state = residency::lock(&self.watcher.state);
            (state.prefetch.staging.free(), state.prefetch.staging.records())
        };
        eventually("staging never came free", || {
            let (free, records) = staging();
            free == records
        });
    }

    /// Wait until the tier holds its whole reserve ready (the fixture's, a
    /// record per staging record, or the experts it lacks where fewer),
    /// every record the refill unmapped retired from its grace: a read ahead
    /// takes a ready record as the ledger derives it (`Prefetch::drive`), so
    /// a test hinting after a step must find the graces retired, not race
    /// their retirement.
    pub(super) fn tier_ready(&self) {
        eventually("the tier's graces never retired", || {
            let state = residency::lock(&self.watcher.state);
            let directory = &state.core.directory;
            directory.host(0).graced() == 0 && !directory.refill_short()
        });
    }

    /// Wait until residency has retired every step ended so far
    /// (`Residency::retire`): each landing their requests waited for is
    /// settled, kept, and no longer an outstanding answer, so a test that
    /// takes residency's lock finds the tier as those steps left it.
    pub(super) fn retired(&self) {
        let shared = self.watcher.shared();
        eventually("residency never retired the steps ended", || {
            let frontier = shared.steps.frontier();
            residency::lock(&self.watcher.state).core.retired >= frontier
        });
    }

    /// Begin a decode step, a group of one, before its launch is configured
    /// (`ExpertStep::decoding`).
    pub(super) fn begun(&self) -> ExpertStep {
        self.group(&[StepRoute::Decode]).pop().unwrap()
    }

    /// Begin a single-row decode step, a group of one, registered on the
    /// load's clock as a production decode launch is (`ExpertStep::decoding`).
    pub(super) fn step(&self) -> ExpertStep {
        self.begun().decoding([row(1000, None)].into_iter(), 0)
    }

    /// Begin a two-row decode step, a group of one: an exact row, then the
    /// one ahead row of its pass at batch row 1 (the row [`Self::front_at`]
    /// names).
    pub(super) fn two_row_step(&self) -> ExpertStep {
        self.begun().decoding([row(1000, None), row(1001, front_row())].into_iter(), 0)
    }

    /// Begin a prompt step, a group of one.
    pub(super) fn prompt_step(&self) -> ExpertStep {
        self.group(&[StepRoute::Grouped]).pop().unwrap()
    }

    /// Begin a group of steps of `routes`, scratch-served where a step of
    /// it is grouped (a prompt's): a decode step never reserves the lent
    /// records, as none does in a load.
    pub(super) fn group(&self, routes: &[StepRoute]) -> Vec<ExpertStep> {
        begin(self.watcher.shared(), routes, routes.contains(&StepRoute::Grouped)).unwrap()
    }

    /// Play a begun decode step's route of `experts` at its one layer, and
    /// the landing launch of its request ([`Self::request_at`]).
    pub(super) fn request(&self, experts: &[usize]) -> ExpertStep {
        let step = self.step();
        self.request_at(&step, 0, experts);
        step
    }

    /// Play `routed_route_streamed`'s resolution of `experts` at layer
    /// `layer` in `step`, which every decode step's route makes at every
    /// streamed layer: one the map holds for the step is a held choice
    /// (`-1 - e`) sourced from its record; one the tier map names is a held
    /// choice sourced from its tier record `t` (as `-2 - t`), served in
    /// place; any other is absent (`e`), sourced from none. Its routing
    /// record holds them; the choices.
    pub(super) fn route_at(&self, step: &ExpertStep, layer: usize, experts: &[usize]) -> Vec<i32> {
        let (map, tiers) = (&self.layers[layer].0, &self.host.maps[layer]);
        let sequence = step.sequence();
        let (choices, sources): (Vec<_>, Vec<_>) = experts
            .iter()
            .map(|&expert| {
                let held = -1 - expert as i32;
                match (map.resolve(expert, sequence), tiers.load(expert)) {
                    (Some(record), _) => (held, record as i32),
                    (None, tier) if tier >= 0 => (held, -2 - tier),
                    _ => (expert as i32, -1),
                }
            })
            .unzip();
        self.route_sourced(step, layer, &choices, &sources);
        choices
    }

    /// Play layer `layer`'s routing record of `choices` (a held one as
    /// `-1 - expert`) in `step`, each choice's source as the route resolved
    /// it (`SOURCE_RECORD`'s word: a tier record `t` as `-2 - t`).
    pub(super) fn route_sourced(&self, step: &ExpertStep, layer: usize, choices: &[i32], sources: &[i32]) {
        let ring = WORDS.routing_words() as usize;
        let record = &self.layers[layer].4;
        let base = (step.sequence() % WORDS.flight) as usize * ring;
        let key_base = (step.sequence() % WORDS.flight) as usize * constants::VERIFY_ROWS as usize * EXPERTS;
        let key_words = &self.keys[layer];
        for expert in 0..EXPERTS {
            key_words.store(key_base + expert, 0);
        }
        for (choice, (&word, &source)) in choices.iter().zip(sources).enumerate() {
            let expert = if word < 0 { -1 - word } else { word };
            record.store(base + constants::ROUTING_EXPERT(choice as u64) as usize, expert);
            record.store(base + WORDS.routing_source(choice as u64) as usize, source);
            if (expert as usize) < EXPERTS {
                key_words.store(key_base + expert as usize, 1.0f32.to_bits() as i32);
            }
        }
        record.store(base + constants::RING_COUNT as usize, choices.len() as i32);
        record.store(base + constants::RING_GUESSES as usize, guesses(step));
        record.store(base + constants::RING_SEQUENCE as usize, low_word(step.sequence()));
    }

    /// Play the route of `experts` at layer `layer` in `step`
    /// ([`Self::route_at`]) and, where any is absent, its request of the
    /// choices, without parking. Whether it requested any.
    pub(super) fn ask_at(&self, step: &ExpertStep, layer: usize, experts: &[usize]) -> bool {
        let choices = self.route_at(step, layer, experts);
        let asks = choices.iter().any(|&choice| choice >= 0);
        if asks {
            self.publish_request(step, layer, &choices);
        }
        asks
    }

    /// Play `routed_route_streamed`'s request of layer `layer`'s `choices`
    /// in `step`'s slot of its file table: the choices and their count,
    /// then the request.
    pub(super) fn publish_request(&self, step: &ExpertStep, layer: usize, choices: &[i32]) {
        let (file, sequence) = (&self.layers[layer].1, step.sequence());
        for (choice, &word) in choices.iter().enumerate() {
            file.store(sequence, 0, choice_word(choice as u64), word);
        }
        file.store(sequence, 0, constants::FILE_COUNT, choices.len() as i32);
        file.request(sequence, 0);
    }

    /// Play the route of `experts` at layer `layer` in `step` and, where it
    /// requests any, its landing launch: parked until the slot is answered, by
    /// the step or its failure (the exchange's rule), landing each entry the
    /// host appends meanwhile ([`Self::land_listed`]), and then the rest.
    pub(super) fn request_at(&self, step: &ExpertStep, layer: usize, experts: &[usize]) {
        if self.ask_at(step, layer, experts) {
            let file = &self.layers[layer].1;
            eventually(&format!("step {}'s request at layer {layer} was never answered", step.sequence()), || {
                self.land_listed(step.sequence(), layer);
                file.answered(step.sequence(), 0)
            });
            self.land_listed(step.sequence(), layer);
        }
    }

    /// Play the decode landing launch at layer `layer` of step `sequence`
    /// where the bank places: each entry its landing list counts for the
    /// step and not yet placed, in landing order, its staging record's
    /// bytes of every tensor converted (the harness's identity form) into
    /// its store record, then its DONE.
    pub(super) fn land_listed(&self, sequence: Step, layer: usize) {
        let Some(list) = &self.landing[layer] else {
            return;
        };
        for (entry, (from, to)) in list.listed(sequence).into_iter().enumerate() {
            if list.done(sequence, entry) {
                continue;
            }
            for kind in 0..3 {
                let mut bytes = vec![0u8; RECORD as usize];
                let at = kind * u64::from(self.staging_records) * RECORD + from as u64 * RECORD;
                // SAFETY: the harness plays the device; the host writes
                // neither the staging record, read whole before its entry,
                // nor the store record, granted, meanwhile.
                unsafe {
                    self.staging.read_shared(at, &mut bytes).unwrap();
                    self.host.tier[kind as usize].write_shared(to as u64 * RECORD, &bytes).unwrap();
                }
            }
            list.place(sequence, entry);
        }
    }

    /// What step `sequence`'s file slot at layer `layer` holds: none while
    /// it is unanswered.
    pub(super) fn verdict(&self, layer: usize, sequence: Step) -> Option<Answer> {
        self.layers[layer].1.answer_of(sequence, 0)
    }

    /// Choice `choice`'s answer at layer `layer` in step `sequence`'s
    /// slot: the tier record its record word names (-2 - t, the device
    /// placing; -1 for a failed read), and whether the slot is answered.
    pub(super) fn answer(&self, layer: usize, sequence: Step, choice: usize) -> (i32, Option<Answer>) {
        let source = self.layers[layer].1.load(sequence, 0, record_word(choice as u64));
        (if source == -1 { -1 } else { -2 - source }, self.verdict(layer, sequence))
    }

    /// The first byte of tier record `record` of tensor `kind`.
    pub(super) fn tiered(&self, kind: usize, record: i32) -> u8 {
        let mut byte = [0u8];
        unsafe { self.host.tier[kind].read_shared(record as u64 * RECORD, &mut byte) }.unwrap();
        byte[0]
    }

    /// The tier record layer `layer`'s tier map names for `expert`, every
    /// tensor's bytes of it whole there: none while it names none.
    pub(super) fn in_tier(&self, layer: usize, expert: usize) -> Option<i32> {
        let record = self.host.maps[layer].load(expert);
        (record >= 0).then(|| {
            for kind in 0..3 {
                assert_eq!(self.tiered(kind, record), (100 * kind + expert) as u8, "expert {expert}'s tier record");
            }
            record
        })
    }

    /// Spin until layer `layer`'s tier map names each of `experts`.
    pub(super) fn tiering(&self, layer: usize, experts: &[usize]) {
        eventually(&format!("experts {experts:?} of layer {layer} never landed in the tier"), || {
            experts.iter().all(|&expert| self.in_tier(layer, expert).is_some())
        });
    }

    /// The experts layer `layer`'s map holds.
    fn held_count(&self, layer: usize) -> usize {
        (0..EXPERTS).filter(|&expert| self.layers[layer].0.held(expert).is_some()).count()
    }

    /// Spin until the watcher holds what layer `layer`'s map holds (it
    /// retired the steps that committed them, or promoted them).
    fn holding_all(&self, layer: usize) {
        let shared = self.watcher.shared();
        eventually("the bank never held what its map holds", || shared.holdings().0[layer] == self.held_count(layer));
    }

    /// The first byte of bank record `record` of tensor `kind`.
    pub(super) fn banked(&self, kind: usize, record: usize) -> u8 {
        let mut byte = [0u8];
        unsafe { self.host.bank.0[kind].read_shared(record as u64 * RECORD, &mut byte) }.unwrap();
        byte[0]
    }

    /// Bank `experts` of layer `layer` as decode does, a request's experts
    /// at a time: a step lands them into the tier, and once it completed the
    /// ranking, which has its reads, promotes each into a record; the next
    /// step reads them again from the bank, so the carry of a chosen expert
    /// is calibrated as used before the next request is ranked; every other
    /// layer routes nothing. Each is mapped to a record holding its bytes.
    pub(super) fn promoted(&self, layer: usize, experts: &[usize]) {
        for chunk in experts.chunks(WORDS.choices as usize) {
            let landing = self.step();
            for index in 0..self.layers.len() {
                match index == layer {
                    true => self.request_at(&landing, index, chunk),
                    false => drop(self.route_at(&landing, index, &[])),
                }
            }
            landing.complete().unwrap();
            let map = &self.layers[layer].0;
            eventually(&format!("experts {chunk:?} of layer {layer} were never promoted"), || {
                chunk.iter().all(|&expert| map.held(expert).is_some())
            });
            for &expert in chunk {
                let record = map.held(expert).unwrap();
                for kind in 0..3 {
                    assert_eq!(self.banked(kind, record), (100 * kind + expert) as u8, "expert {expert}'s bank record");
                }
            }
            let again = self.step();
            for index in 0..self.layers.len() {
                drop(self.route_at(&again, index, if index == layer { chunk } else { &[] }));
            }
            again.complete().unwrap();
        }
        self.holding_all(layer);
    }

    /// The (expert, bank record) pairs of layer `layer`'s seed list for
    /// `step`, as `routed_copy` copies and `routed_seed_commit` commits
    /// them after its last round there: none where the list is another
    /// step's.
    pub(super) fn seed_pairs(&self, step: &ExpertStep, layer: usize) -> Vec<(i32, i32)> {
        let seeds = &self.seeds[layer];
        if seeds.load(constants::LIST_SEQUENCE as usize) != low_word(step.sequence()) {
            return Vec::new();
        }
        let first = self.seeded_from as i32;
        listed(seeds).into_iter().map(|(expert, record)| (expert, first + record)).collect()
    }

    /// Play `routed_seed_commit` of `step` at layer `layer`, after its last
    /// round there: each seed the step's list names is committed by the
    /// step, which the host maps once the device is past it. The seeds;
    /// none where the list is another step's.
    pub(super) fn commit_seeds(&self, step: &ExpertStep, layer: usize) -> Vec<(i32, i32)> {
        let pairs = self.seed_pairs(step, layer);
        for &(_, record) in &pairs {
            self.commits.store(record as usize, low_word(step.sequence()));
        }
        pairs
    }

    /// Bank `experts` of layer `layer` as a prompt group does: a group of
    /// one prompt step routing them there (and nothing elsewhere) seeds
    /// them, its seed commits played. The seeds.
    pub(super) fn seeded(&self, layer: usize, experts: &[usize]) -> Vec<(i32, i32)> {
        let step = self.prompt_step();
        let mut seeds = Vec::new();
        for index in 0..self.layers.len() {
            self.scratch(&step, index, if index == layer { experts } else { &[] });
            let committed = self.commit_seeds(&step, index);
            if index == layer {
                seeds = committed;
            }
        }
        step.complete().unwrap();
        let map = &self.layers[layer].0;
        eventually("the seeds were never mapped", || {
            seeds.iter().all(|&(expert, record)| map.held(expert as usize) == Some(record as usize))
        });
        self.holding_all(layer);
        seeds
    }

    /// Play `routed_scratch_request` at layer `layer` of `step`, routing
    /// to `flagged`, and the device arriving at each round, then parking
    /// until it is acknowledged: the (staging or conveyor record, expert)
    /// pairs each round converts.
    pub(super) fn scratch(&self, step: &ExpertStep, layer: usize, flagged: &[usize]) -> Vec<Vec<(i32, i32)>> {
        self.publish(step, layer, flagged);
        self.rounds(step, layer)
    }

    /// The flags of `step`'s chain place, its group's `n`th.
    fn flags(&self, step: &ExpertStep) -> &Words {
        let first = step.scratch_group().expect("a scratch request's step is scratch-served").first();
        match step.sequence() - first {
            0 => &self.flags,
            1 => &self.second,
            place => panic!("the harness has two chain places, not {}", place + 1),
        }
    }

    /// Play `routed_scratch_request`'s publication at layer `layer` of
    /// `step`, routing to `flagged`: its place's flags, then the request in
    /// its slot's SCRATCH_ASK lane.
    pub(super) fn publish(&self, step: &ExpertStep, layer: usize, flagged: &[usize]) {
        let flags = self.flags(step);
        for expert in 0..EXPERTS {
            flags.store(expert, i32::from(flagged.contains(&expert)));
        }
        self.layers[layer].2.request(step.sequence(), constants::SCRATCH_ASK);
    }

    /// Play the device arriving at each round of `step`'s published request
    /// at layer `layer` that parks, then parking until it is acknowledged:
    /// round 0, and the rounds the count of records round 0's return
    /// carries gives records (`routed_scratch_grids`). The lists
    /// [`Self::scratch`] returns, one a round with records.
    pub(super) fn rounds(&self, step: &ExpertStep, layer: usize) -> Vec<Vec<(i32, i32)>> {
        self.rounds_arriving(step, layer, true)
    }

    /// [`Self::rounds`], each round's experts checked whole where it
    /// converts them from ([`Self::from_conveyor`]) as it is answered,
    /// before the device arrives at the next, whose arrival frees them for
    /// other reads: where records or slots cycle within a request.
    pub(super) fn rounds_checked(&self, step: &ExpertStep, layer: usize) -> Vec<Vec<(i32, i32)>> {
        let mut rounds = Vec::new();
        self.park_answering(step, layer, true, |index| {
            let pairs = self.round_listed(step, layer, index);
            self.from_conveyor(&pairs);
            rounds.push(pairs);
        });
        rounds
    }

    /// Like [`Self::rounds_checked`], but supports compact scratch slot remapping
    /// (`slot != expert`): verifies every `(from, slot)` holds one consistent
    /// expert across all 3 tensors (`(100 * kind + expert) as u8`), returns the
    /// decoded `(expert, slot)` pairs across rounds, and checks `window[expert] == slot`.
    pub(super) fn rounds_checked_compact(&self, step: &ExpertStep, layer: usize) -> Vec<(i32, i32)> {
        let mut pairs = Vec::new();
        self.park_answering(step, layer, true, |index| {
            for (from, slot) in self.round_listed(step, layer, index) {
                assert!(
                    (0..self.window_slots as i32).contains(&slot),
                    "compact slot {slot} outside window_slots {}",
                    self.window_slots
                );
                assert!(from < self.conveyor_records as i32, "from {from} out of conveyor range");
                let read = |kind: u64| match from {
                    0.. => self.conveyed(kind, from),
                    _ => self.slotted(kind, -1 - from),
                };
                let expert = i32::from(read(0));
                for kind in 0..3 {
                    assert_eq!(
                        read(kind),
                        (100 * kind + expert as u64) as u8,
                        "inconsistent tensor {kind} bytes for expert {expert} in from={from} -> slot={slot}"
                    );
                }
                pairs.push((expert, slot));
            }
        });
        pairs
    }

    /// [`Self::rounds`], the device arriving at the round after the last
    /// with records only where `after` says; else it arrives there later
    /// ([`Self::arrive_after`]).
    pub(super) fn rounds_arriving(&self, step: &ExpertStep, layer: usize, after: bool) -> Vec<Vec<(i32, i32)>> {
        let converting = self.park_arriving(step, layer, after);
        (0..converting as u64).map(|index| self.round_listed(step, layer, index)).collect()
    }

    /// The (from, expert) entries round `index` of `step`'s request at
    /// `layer` lists, in landing order; none for a list of another step.
    pub(super) fn round_listed(&self, step: &ExpertStep, layer: usize, index: u64) -> Vec<(i32, i32)> {
        self.round_lists[layer][index as usize].listed(step.sequence())
    }

    /// Play the device arriving at every round of `step`'s request at layer
    /// `layer`, each once the one before is answered (a failed step's runs
    /// on unparked): what the last round's lane holds.
    pub(super) fn every_round(&self, step: &ExpertStep, layer: usize) -> Answer {
        let (scratch, sequence) = (&self.layers[layer].2, step.sequence());
        for index in 0..WORDS.rounds {
            scratch.request(sequence, round(index));
            until_answered(scratch, sequence, round(index));
        }
        scratch.answer_of(sequence, last_round()).expect("every round is answered")
    }

    /// Play the parks of [`Self::rounds`]: the rounds with records, then
    /// the round after them, its slot's next, which its host answered
    /// before the last (its arrival frees the last round's records).
    pub(super) fn park(&self, step: &ExpertStep, layer: usize) -> usize {
        self.park_arriving(step, layer, true)
    }

    /// [`Self::park`], arriving at the round after the last with records
    /// only where `after` says.
    fn park_arriving(&self, step: &ExpertStep, layer: usize, after: bool) -> usize {
        self.park_answering(step, layer, after, |_| {})
    }

    /// [`Self::park_arriving`], `answered` called with each round with
    /// records as it is answered, before the device arrives at the next.
    fn park_answering(&self, step: &ExpertStep, layer: usize, after: bool, mut answered: impl FnMut(u64)) -> usize {
        let (scratch, sequence) = (&self.layers[layer].2, step.sequence());
        let (mut converting, mut index) = (1, 0);
        while index < (converting + u64::from(after)).min(WORDS.rounds) {
            scratch.request(sequence, round(index));
            assert_eq!(until_answered(scratch, sequence, round(index)), Answer::Answered);
            if index == 0 {
                self.tier_copy(sequence, layer);
                converting = (scratch.load(sequence, round(0), constants::SCRATCH_STAGED) as u64)
                    .div_ceil(ROUND_RECORDS);
                if converting == 0 {
                    break;
                }
            }
            if index < converting {
                answered(index);
            }
            index += 1;
        }
        assert_eq!(scratch.answer_of(sequence, last_round()), Some(Answer::Answered));
        converting as usize
    }

    /// Play `step`'s fill at `(layer, window)`, checking each listed `(from, slot)`
    /// holds `window * window_slots + slot` whole in the conveyor and writing it
    /// into `scratch[slot]`: the global experts converted in `window`, ascending.
    pub(super) fn rounds_window(&self, step: &ExpertStep, layer: usize, window: u64) -> Vec<i32> {
        let (scratch, sequence) = (&self.layers[layer].2, step.sequence());
        let base = window * self.window_rounds;
        let last = base + self.window_rounds - 1;
        let (mut converting, mut index, mut experts) = (1, 0, Vec::new());
        while index < converting.min(self.window_rounds) {
            let lane = round(base + index);
            scratch.request(sequence, lane);
            assert_eq!(until_answered(scratch, sequence, lane), Answer::Answered);
            if index == 0 {
                self.tier_copy(sequence, layer);
                converting = (scratch.load(sequence, round(base), constants::SCRATCH_STAGED) as u64)
                    .div_ceil(ROUND_RECORDS);
                if converting == 0 {
                    break;
                }
            }
            if index < converting {
                for (from, slot) in self.round_listed(step, layer, base + index) {
                    assert!(
                        (0..self.window_slots as i32).contains(&slot),
                        "slot {slot} outside window_slots {}",
                        self.window_slots
                    );
                    let expert = window as i32 * self.window_slots as i32 + slot;
                    assert!(from >= 0 && from < self.conveyor_records as i32, "from {from}");
                    for kind in 0..3 {
                        let byte = self.conveyed(kind, from);
                        assert_eq!(byte, (100 * kind + expert as u64) as u8, "expert {expert} in conveyor {from}");
                        unsafe {
                            self.scratch[kind as usize]
                                .write_shared(slot as u64 * RECORD, &[byte; RECORD as usize])
                                .unwrap();
                        }
                    }
                    experts.push(expert);
                }
            }
            index += 1;
        }
        assert_eq!(scratch.answer_of(sequence, round(last)), Some(Answer::Answered));
        experts.sort_unstable();
        experts
    }

    /// Play `step`'s fill at `(layer, window)` supporting both conveyor records
    /// (`from >= 0`) and lent scratch slots (`from < 0`), verifying each entry's
    /// bytes match `window * window_slots + slot`, copying into `scratch[slot]`,
    /// and returning all `(from, slot)` pairs listed across the window's rounds.
    pub(super) fn rounds_window_listed(&self, step: &ExpertStep, layer: usize, window: u64) -> Vec<(i32, i32)> {
        let (scratch, sequence) = (&self.layers[layer].2, step.sequence());
        let base = window * self.window_rounds;
        let last = base + self.window_rounds - 1;
        let (mut converting, mut index, mut listed) = (1, 0, Vec::new());
        while index < converting.min(self.window_rounds) {
            let lane = round(base + index);
            scratch.request(sequence, lane);
            assert_eq!(until_answered(scratch, sequence, lane), Answer::Answered);
            if index == 0 {
                self.tier_copy(sequence, layer);
                converting = (scratch.load(sequence, round(base), constants::SCRATCH_STAGED) as u64)
                    .div_ceil(ROUND_RECORDS);
                if converting == 0 {
                    break;
                }
            }
            if index < converting {
                for (from, slot) in self.round_listed(step, layer, base + index) {
                    assert!(
                        (0..self.window_slots as i32).contains(&slot),
                        "slot {slot} outside window_slots {}",
                        self.window_slots
                    );
                    let expert = window as i32 * self.window_slots as i32 + slot;
                    for kind in 0..3 {
                        let byte = if from >= 0 {
                            self.conveyed(kind, from)
                        } else {
                            let lent_slot = (-1 - from) as u64;
                            let mut bytes = [0u8; RECORD as usize];
                            unsafe { self.scratch[kind as usize].read_shared(lent_slot * RECORD, &mut bytes) }.unwrap();
                            bytes[0]
                        };
                        assert_eq!(byte, (100 * kind + expert as u64) as u8, "expert {expert} from {from}");
                        unsafe {
                            self.scratch[kind as usize]
                                .write_shared(slot as u64 * RECORD, &[byte; RECORD as usize])
                                .unwrap();
                        }
                    }
                    listed.push((from, slot));
                }
            }
            index += 1;
        }
        assert_eq!(scratch.answer_of(sequence, round(last)), Some(Answer::Answered));
        listed
    }

    /// Play the device arriving at round `round` of `step`'s request at
    /// `layer`, the round after its last with records, which its host
    /// answered before the last.
    pub(super) fn arrive_after(&self, step: &ExpertStep, layer: usize, round_index: u64) {
        let (scratch, sequence) = (&self.layers[layer].2, step.sequence());
        scratch.request(sequence, round(round_index));
        assert_eq!(until_answered(scratch, sequence, round(round_index)), Answer::Answered);
    }

    /// Play the device's tier copy after `sequence`'s round 0: each
    /// (tier record, scratch slot) the tier list names for the step, the
    /// tier record's bytes of every routed tensor into the expert's slot.
    fn tier_copy(&self, sequence: u64, layer: usize) {
        let tiered = &self.tiered[layer];
        if tiered.load(constants::LIST_SEQUENCE as usize) != low_word(sequence) {
            return;
        }
        let records = u32::try_from(self.host.tier[0].extents()[0]).unwrap();
        for (records, slots) in self.host.views(records).iter().zip(&self.scratch) {
            // Slot `e` holds expert `e`.
            for (record, expert) in listed(tiered) {
                let mut bytes = vec![0u8; RECORD as usize];
                // SAFETY: the harness plays the device; nothing else
                // writes the record or the slot meanwhile.
                unsafe {
                    records.tensor(record as u64).read_shared(0, &mut bytes).unwrap();
                    slots.write_shared(expert as u64 * RECORD, &bytes).unwrap();
                }
            }
        }
    }

    /// The experts each convert round of `scratch` lists.
    pub(super) fn converted(
        &self,
        step: &ExpertStep,
        layer: usize,
        flagged: &[usize],
    ) -> Vec<Vec<i32>> {
        self.scratch(step, layer, flagged)
            .into_iter()
            .map(|round| round.into_iter().map(|(_, expert)| expert).collect())
            .collect()
    }

    /// Spin until a conveyor record holds expert `expert` whole (the
    /// watcher took a request that reads it).
    pub(super) fn conveying(&self, expert: i32) {
        eventually(&format!("expert {expert} was never conveyed"), || self.holding(expert).is_some());
    }

    /// The conveyor record whose every tensor holds expert `expert`'s
    /// bytes, if one does.
    pub(super) fn holding(&self, expert: i32) -> Option<i32> {
        (0..self.conveyor_records as i32)
            .find(|&record| (0..3).all(|kind| self.conveyed(kind, record) == (100 * kind + expert as u64) as u8))
    }

    /// The first byte of conveyor record `record` of tensor `kind`.
    fn conveyed(&self, kind: u64, record: i32) -> u8 {
        let mut byte = [0u8];
        let at = kind * self.conveyor_records * RECORD + record as u64 * RECORD;
        unsafe { self.conveyor.read_shared(at, &mut byte) }.unwrap();
        byte[0]
    }

    /// The first byte of scratch slot `slot` of tensor `kind`.
    fn slotted(&self, kind: u64, slot: i32) -> u8 {
        let mut byte = [0u8];
        unsafe { self.scratch[kind as usize].read_shared(slot as u64 * RECORD, &mut byte) }.unwrap();
        byte[0]
    }

    /// Each listed `(from, expert)` converts from a conveyor record or, a
    /// negative `from`, scratch slot -1 - `from`, holding the expert whole;
    /// the experts, ascending.
    pub(super) fn from_conveyor(&self, listed: &[(i32, i32)]) -> Vec<i32> {
        let mut experts = listed
            .iter()
            .map(|&(from, expert)| {
                assert!(from < self.conveyor_records as i32, "expert {expert} converted from record {from}");
                for kind in 0..3 {
                    let held = match from {
                        0.. => self.conveyed(kind, from),
                        _ => self.slotted(kind, -1 - from),
                    };
                    assert_eq!(held, (100 * kind + expert as u64) as u8, "expert {expert} from {from}");
                }
                expert
            })
            .collect::<Vec<_>>();
        experts.sort_unstable();
        experts
    }

    /// The experts of listed `(from, expert)`, ascending.
    pub(super) fn experts(listed: &[(i32, i32)]) -> Vec<i32> {
        let mut experts = listed.iter().map(|&(_, expert)| expert).collect::<Vec<_>>();
        experts.sort_unstable();
        experts
    }

    /// Of listed `(from, expert)`, each expert converted from a scratch
    /// slot, with the slot.
    pub(super) fn from_slots(listed: &[(i32, i32)]) -> Vec<(i32, i32)> {
        listed.iter().filter(|&&(from, _)| from < 0).map(|&(from, expert)| (expert, -1 - from)).collect()
    }

    /// Play a decode step whose second layer's route requests `expert`, read
    /// on demand; every other layer chooses nothing.
    pub(super) fn demand_step(&self, expert: usize) {
        let step = self.step();
        self.route_at(&step, 0, &[]);
        self.request_at(&step, 1, &[expert]);
        for layer in 2..self.layers.len() {
            self.route_at(&step, layer, &[]);
        }
        step.complete().unwrap();
    }

    /// Play `step`'s landing launch at layer `layer` ending on its still pulse,
    /// as its kernel does when the host's pulse stood still past its
    /// patience.
    pub(super) fn expire(&self, step: &ExpertStep, layer: usize) {
        self.layers[layer].1.expire(step.sequence(), 0);
    }

    /// Play `step`'s landing launch at layer `layer` finding a state the
    /// protocol never reaches, as its kernel records it.
    pub(super) fn violate(&self, step: &ExpertStep, layer: usize) {
        self.layers[layer].1.violate(step.sequence(), 0);
    }

    /// The watchdog's report, once it trips, taken: its test expected it.
    pub(super) fn tripped(&self) -> String {
        awaited("the exchange's watchdog tripped", || self.trip.take())
    }

    /// Play layer `layer`'s front ring naming `experts` its front row chose
    /// in `step`, a two-row step ([`Self::two_row_step`]), each as rank 0
    /// of batch row 1, its ahead row, at weight 0: `resolve` publishes it
    /// once the step's request there is out, so it also shows the step
    /// routed the layer.
    pub(super) fn front_at(&self, step: &ExpertStep, layer: usize, experts: &[i32]) {
        let ring = &self.layers[layer].6;
        for (index, &expert) in experts.iter().enumerate() {
            let entry = constants::HINT_ENTRY(index as u64) as usize;
            ring.store(entry + constants::HINT_EXPERT as usize, expert);
            ring.store(entry + constants::HINT_RANK as usize, 0);
            ring.store(entry + constants::HINT_ROW as usize, 1);
            ring.store(entry + constants::HINT_WEIGHT as usize, 0);
        }
        ring.store(constants::RING_COUNT as usize, experts.len() as i32);
        ring.store(constants::RING_GUESSES as usize, guesses(step));
        ring.store(constants::RING_SEQUENCE as usize, low_word(step.sequence()));
    }

    pub(super) fn staged(&self, kind: u64, record: i32) -> u8 {
        let mut byte = [0u8];
        let at = kind * u64::from(self.staging_records) * RECORD + record as u64 * RECORD;
        unsafe { self.staging.read_shared(at, &mut byte) }.unwrap();
        byte[0]
    }
}

/// A list's (from, to) entries, up to its count.
pub(super) fn listed(list: &Words) -> Vec<(i32, i32)> {
    (0..list.load(constants::LIST_COUNT as usize) as usize)
        .map(|index| {
            let entry = magnitude_kernels::constants::LIST_ENTRY(index as u64) as usize;
            (
                list.load(entry + constants::LIST_FROM as usize),
                list.load(entry + constants::LIST_TO as usize),
            )
        })
        .collect()
}

/// A line holds back every read ahead behind it however late its reads are
/// submitted again: each read's end waits a second before it resubmits,
/// longer than a volume takes to read one of its reads, so its ends pile up
/// on the workers, and a read of the line stays queued all the same
/// (`Ahead`).
#[test]
fn a_line_holds_back_a_read_ahead_however_late_its_reads_resubmit() {
    let _alone = alone();
    let line = Ahead::resubmitting_after("late-line", Duration::from_secs(1));
    let held = line.read(seismic_io::Want::undated(1.));
    std::thread::sleep(Duration::from_secs(2));
    assert!(held.running(), "a read ahead was taken past the line");
    drop(held);
    line.finish();
}

/// A decode launch's batch row at `position`, of request 1's pass.
/// The guess kinds word `step`'s rings and records carry (RING_GUESSES):
/// each of its front rows (STEP_FRONT's bits) running on a chained guess.
pub(super) fn guesses(step: &ExpertStep) -> i32 {
    let chained = crate::GuessKind::Chained.word();
    magnitude_kernels::step_guesses((0..u32::BITS as usize).filter(|&row| step.front() >> row & 1 == 1).map(|row| (row, chained)))
}

pub(super) fn row(position: u64, ahead: Option<AheadOf>) -> DecodeRow {
    DecodeRow { position, request: crate::operation::RequestId(1), ahead, token: None }
}

/// The front row of a pass of one exact row: its guess.
pub(super) fn front_row() -> Option<AheadOf> {
    Some(AheadOf::new(1, 0, 0))
}
