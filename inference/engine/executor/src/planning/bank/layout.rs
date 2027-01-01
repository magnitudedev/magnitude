use super::{BankBinding, BankPaths, ExpertBankPlan, RecordTensors, RegionWords, RoutedTensor};
use crate::memory::ClaimDemand;
use crate::planning::resources::FlightDepth;
use crate::planning::weights::representation_bytes;
use magnitude_kernels::constants;
use seismic::Element;

/// A part of a streamed routed layer's bank its graphs bind (`BankPort`),
/// beside its banked expert stacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BankPart {
    /// A chain place's step word, which the run's first streamed layer sets
    /// to its sequence and every streamed entry of the run reads.
    Step,
    /// Whether the prompt group being encoded is resident: every streamed
    /// layer whole and its experts run in the group's pass, so its fronts
    /// request nothing (`routed_scratch_request`). The host writes it as it
    /// begins a group, before encoding any of its runs.
    Resident,
    /// The layer's map, `[E, MAP_WORDS]`: its view of its group's map
    /// ([`Self::Map`]), the layer's expert `e` at the group's entry
    /// `home + e` (`ExpertBankPlan::home`).
    SlotMap,
    /// The layer's bank group's map, `[GM, MAP_WORDS]`: every member
    /// layer's map, end to end, each entry the bank record holding its
    /// expert and the steps it holds it for, the host its one writer
    /// (`streaming_words.seismic`'s map), which a decode route resolves
    /// through (`routed_route_streamed`'s `map`).
    Map,
    /// The layer's tier map: the host tier record holding each of its
    /// experts whole, or -1, where the bank has a host tier
    /// (`routed_route_streamed`'s `tier`).
    TierMap,
    /// The layer's bank group's host tier records of routed tensor `kind`,
    /// where the bank has a host tier: what the decode entries read a
    /// tier-served choice from in place, and the host's promotions copy
    /// into the bank.
    Tier { kind: RoutedTensor },
    /// The layer's tables of the exchange (streaming_words.seismic): its
    /// file kind's (`file`, the decode route's requests of the experts
    /// neither the bank nor the tier holds, `routed_land`'s slot) and
    /// its scratch kind's (`scratch`, a scratch-served step's request and
    /// rounds), each a slot for each step in flight (`RegionWords::file`,
    /// `RegionWords::scratch`).
    FileTable,
    ScratchTable,
    /// The layer's routing records, one for each step in flight
    /// (`RegionWords::flight`), ring words each.
    Routing,
    /// The layer's key records, `[FLIGHT, VERIFY_ROWS, E]` (`RegionWords::flight`):
    /// each row's selection key of every expert, as f32 bits, beside its
    /// routing record (streaming_words.seismic's keys), which placement
    /// ranks by.
    Keys,
    /// The layer's front ring, ring words (streaming_words.seismic): every
    /// choice of the step's front rows there (`resolve`), protected where
    /// held and read ahead where absent for the step the front row's token
    /// is exact in.
    Front,
    /// The layer's policy words (`POLICY_WORDS`), the host's between
    /// flights (the watcher's `publish_policy`): its POLICY_WHOLE word,
    /// nonzero while the layer's group is whole (nothing misses there, so
    /// its landing launch and the hints of it are not encoded, and its route is
    /// the whole form: the resident route and its routing record,
    /// `routed_route_whole`, `routed_select_whole`); its home; and the
    /// lines the route's assignment reads (`streaming_words.seismic`'s
    /// policy).
    Policy,
    /// The layer's site kind's table of the exchange (`site [FLIGHT, R]`,
    /// `RegionWords::site`), the rows its requests carry (`site_rows
    /// [FLIGHT, VERIFY_ROWS, H]` f32) and the CPU's answers' sums
    /// (`site_output [FLIGHT, VERIFY_ROWS, H]` f32), one slot for each group
    /// in flight (`routed_site_request`, `routed_down_sited`,
    /// `routed_output_sited`; streaming_words.seismic's site kind), where
    /// the layer has a CPU site: host-shared, the CPU pool's
    /// (`experts::site`).
    SiteTable,
    SiteRows,
    SiteOutput,
    /// The layer's bank group's commits: each record's step whose seed the
    /// device committed in it (`routed_seed_commit`).
    Commits,
    /// The conveyor of routed tensor `kind` in the layer's stored form: its
    /// records, a view of the lender's (`ConveyorCarrier`), which a scratch
    /// round's landing launch (`routed_round`) converts from.
    Conveyor { kind: RoutedTensor },
    /// The staging pool of routed tensor `kind`, the layer's stored form's,
    /// which the layer's decode landing launch (`routed_land`) converts
    /// from where the host places, a miss's record then the bank's own
    /// (`experts::landing`); and that launch's landing list
    /// (`streaming_words.seismic`'s, its entries each (staging record, bank
    /// record, DONE)), which the host appends to as each record's read
    /// lands, while the launch runs. Staging only where the host places;
    /// the list for every layer, which every landing launch declares.
    Staging { kind: RoutedTensor },
    LandingList,
    /// The decode landing launch's grid (`routed_land`'s), which the
    /// layer's route writes each step (`resolve`'s `land_grid`): the
    /// device's own, the layer's, read by the landing launch that follows
    /// the route in the step's queue.
    LandGrid,
    /// The scratch tier's view of routed tensor `kind` in the layer's form:
    /// slot `e` holding expert `e`, a view of the scratch the lender lends
    /// every prompt group ([`ScratchPlan`]), which the rounds convert cold
    /// experts into and the pass reads them from.
    Scratch { kind: RoutedTensor },
    /// A chain place's scratch flags, scratch round `round`'s landing list
    /// (its landing launch's, `routed_round`: each conveyed expert's
    /// (conveyor record or scratch slot, scratch slot), appended as its read
    /// lands), the tier list (a step's experts the host tier keeps whole, each
    /// (tier record, scratch slot): its tier copy after round 0) and the
    /// seed list (a prompt group's last step beside a host tier: its seeds'
    /// copy from their scratch slots into their bank records, then commit),
    /// the last two each layer's own.
    ScratchFlags,
    RoundList { round: u8 },
    TierList,
    SeedList,
    /// The launch grid a scratch request's round 0 writes of the tier list
    /// (`routed_list_grid`), on which the tier copy launches: none of a list
    /// of no entries for the step; and the list it stages in device memory
    /// beside it, which the tier copy reads.
    TierGrid,
    TierStaged,
    /// The seed list's launch grid and its staging in device memory, as the
    /// tier list's (`routed_list_grid`), on which the seed copy launches.
    SeedGrid,
    SeedStaged,
    /// The round grids a scratch request's round 0 writes
    /// (`routed_scratch_grids`), each round's park grid, which its later
    /// rounds' landing launches dispatch on.
    ScratchGrids,
    /// The layer's group reads: of each record of a group in flight
    /// (`FlightDepth::groups`) and each chain place, the choices of
    /// the merge set its pass grouped from that place routed to each expert
    /// (`routed_group`'s `counts`, `[E]`), zero where no pass began there.
    /// A group holds its record from its beginning, when the host zeroes
    /// it, until every step of it has ended, when the host reads it.
    GroupReads,
    /// Constant `[P, 1]` `i32` tensor (`0..P`) whose row `w` is bound to
    /// the fill graph's `window` port (`[1] i32`) per window submission.
    Window,
    /// Host-shared `[P, widest]` `i32` table per layer whose row `w`
    /// (`[experts_l] i32`) maps each expert to its scratch slot in window `w`
    /// (`-1` if outside window `w`), bound per window submission.
    WindowTable,
}

impl BankPart {
    /// Whether the part is a chain place's, which each run binds at its own
    /// place: a prompt group's steps' graphs interleave, each reading its
    /// own step, and every step requests at a layer before it is served
    /// there (`routed_scratch_request`); a group's reads at each record's
    /// places, a pass binding its group's record at its merge set's first.
    pub fn placed(self) -> bool {
        matches!(self, Self::Step | Self::ScratchFlags | Self::GroupReads)
    }

    /// Whether the part is bound per window submission (`Window`,
    /// `WindowTable`, `RoundList`) rather than statically across the whole
    /// layer.
    pub fn windowed(self) -> bool {
        matches!(self, Self::Window | Self::WindowTable | Self::RoundList { .. })
    }

    /// The instances of a placed part of a load of `places` chain places
    /// flying at `flights`.
    pub fn instances(self, flights: FlightDepth, places: u64) -> u64 {
        match self {
            Self::GroupReads => flights.steps(places),
            _ => places,
        }
    }

    /// Every part a streamed layer's bank of `rounds` convert rounds may
    /// hold, of which [`ExpertBankPlan::held_parts`] keeps those a layer
    /// holds.
    pub(crate) fn every(rounds: u64) -> impl Iterator<Item = Self> {
        // Exhaustive, so a part added to the bank is listed below.
        let _listed = |part: Self| match part {
            Self::Step
            | Self::Resident
            | Self::SlotMap
            | Self::Map
            | Self::TierMap
            | Self::Tier { .. }
            | Self::FileTable
            | Self::ScratchTable
            | Self::Front
            | Self::Routing
            | Self::Keys
            | Self::Policy
            | Self::SiteTable
            | Self::SiteRows
            | Self::SiteOutput
            | Self::Commits
            | Self::Conveyor { .. }
            | Self::Staging { .. }
            | Self::LandingList
            | Self::LandGrid
            | Self::Scratch { .. }
            | Self::ScratchFlags
            | Self::RoundList { .. }
            | Self::TierList
            | Self::SeedList
            | Self::TierGrid
            | Self::TierStaged
            | Self::SeedGrid
            | Self::SeedStaged
            | Self::ScratchGrids
            | Self::GroupReads
            | Self::Window
            | Self::WindowTable => (),
        };
        let records = RoutedTensor::ALL.into_iter().flat_map(|kind| {
            [Self::Tier { kind }, Self::Conveyor { kind }, Self::Staging { kind }, Self::Scratch { kind }]
        });
        let rounds = (0..=u8::MAX).take_while(move |&round| u64::from(round) < rounds).map(|round| Self::RoundList { round });
        [
            Self::Step,
            Self::Resident,
            Self::SlotMap,
            Self::Map,
            Self::TierMap,
            Self::FileTable,
            Self::ScratchTable,
            Self::Front,
            Self::Routing,
            Self::Keys,
            Self::Policy,
            Self::SiteTable,
            Self::SiteRows,
            Self::SiteOutput,
            Self::Commits,
            Self::LandingList,
            Self::LandGrid,
            Self::ScratchFlags,
            Self::TierList,
            Self::SeedList,
            Self::TierGrid,
            Self::TierStaged,
            Self::SeedGrid,
            Self::SeedStaged,
            Self::ScratchGrids,
            Self::GroupReads,
            Self::Window,
            Self::WindowTable,
        ]
        .into_iter()
        .chain(records)
        .chain(rounds)
    }
}

/// Validated concurrent-DMA compute stall share (`1 - alone / beside` in
/// `[0.0, 1.0)`). Finite, non-negative, and strictly `< 1.0` by construction so
/// `Eq` is sound and `1.0 / (1.0 - s)` can never divide by zero or produce `NaN`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StallShare(f64);

impl Eq for StallShare {}

impl StallShare {
    /// Validate a measured `stall_share` (`1 - alone / beside`): returns `None`
    /// for non-finite values or total stall (`>= 1.0`), normalizing `<= 0.0`
    /// measurement noise to `0.0`.
    pub fn new(share: f64) -> Option<Self> {
        if !share.is_finite() || share >= 1.0 {
            return None;
        }
        Some(Self(if share <= 0.0 { 0.0 } else { share }))
    }

    /// Validated stall share in `[0.0, 1.0)`.
    pub fn get(self) -> f64 {
        self.0
    }

    /// Measured CE contention multiplier `1 + host_share * (s / (1 - s))`
    /// (from `beside / alone = 1 / (1 - s)`).
    pub fn contention_factor(self, host_share: f64) -> f64 {
        1.0 + host_share.clamp(0.0, 1.0) * (self.0 / (1.0 - self.0))
    }
}

/// Measured link & device rates governing single-authority admission and batch
/// sizing of `BankLayout::vram_stage` (`ExpertBankPlan::vram_stage_half_bytes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillStageRates {
    /// Measured CE DMA H2D line (`TierCopyCosts::transfer`: latency + s/B).
    pub h2d: magnitude_cost_model::ReadLine,
    /// Measured bulk host-mapped SM-pull rate (`routed_copy` `whole_seconds`
    /// over `TIER_COPY_PROBE`: s/B).
    pub sm_pull: magnitude_cost_model::ReadLine,
    /// Measured VRAM-local HBM streaming rate (`1 / line_stream_bps`: s/B),
    /// charging the extra VRAM raw stage write + read.
    pub vram: magnitude_cost_model::ReadLine,
    /// Measured concurrent-DMA compute stall share (`TierCopyCosts::stall_share`,
    /// `1 - alone / beside` in `[0, 1)`), or `None` when unmeasured.
    pub stall_share: Option<StallShare>,
    /// Measured routed zero-copy / SM-stage read line (`TierCopyCosts::sm_stage_byte_seconds`),
    /// used alongside `h2d` and `step_round_trip` to match `TierServicePrices::from_lines`
    /// in `ExpertBankPlan::direct_tier_for_group`.
    pub sm_stage: Option<magnitude_cost_model::ReadLine>,
    /// Measured host-synchronized GPU step round-trip latency
    /// (`ExecutorCosts::step_round_trip_seconds`), used alongside `h2d` and
    /// `sm_stage` to decide `ExpertBankPlan::direct_tier_for_group`.
    pub step_round_trip: Option<magnitude_cost_model::Nanoseconds>,
}

/// One allocation of a bank (`ExpertBankPlan::layout`): how it is held, and
/// so what it is charged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BankAllocation {
    /// Host-shared (`Tensor::shared`): its bytes.
    Shared { element: Element, extents: Vec<u64> },
    /// Host-shared padded records (`Tensor::shared_records`): leading-axis
    /// records spaced `slot_bytes` apart for aligned zero-bounce direct I/O
    /// while binding to native record ports with logical shape `extents`.
    SharedRecords { element: Element, extents: Vec<u64>, slot_bytes: u64 },
    /// Coherent words the host and the device exchange (`Tensor::words`):
    /// its bytes.
    Words { element: Element, extents: Vec<u64> },
    /// Coherent words whose order across the device's queues the
    /// exchange's protocol gives (`Tensor::protocol_words`): a layer's
    /// scratch table, whose slots a step's front requests on the compute
    /// queue and its fill waits on beside it. Its bytes.
    Protocol { element: Element, extents: Vec<u64> },
    /// The device's own, zeroed (`Tensor::zeros`): its bytes.
    Device { element: Element, extents: Vec<u64> },
    /// Group `group`'s records of routed tensor `kind` in tier `tier`: its
    /// region of the group's slab store in the tier's granule pool
    /// (`ExpertBankPlan::regions`), a record a granule, claimed as the
    /// group commits it. Charged nothing here: the pool's granules are the
    /// records' charge (`ExpertBankPlan::resident_charge`,
    /// `ExpertBankPlan::host_charge`).
    Records { tier: BankTier, group: usize, kind: RoutedTensor },
    /// The lent records of group `group`'s records of routed tensor `kind`
    /// in tier `tier` (`ExpertBankPlan::lent`, `ExpertBankPlan::host_lent`):
    /// `extents` `[lent, m0, m1]` of `element`, one contiguous allocation
    /// committed at load and never freed, which the conveyor and the
    /// scratch lie in plainly and the store's first `lent` records view.
    /// Its bytes, under the tier's contract (`HostTier::contract`).
    Lent { tier: BankTier, group: usize, kind: RoutedTensor, element: Element, extents: Vec<u64> },
    /// A banked stack's per-expert second-level scale, imported as its
    /// resident plan holds it: its resident bytes.
    Imported(super::super::weights::WeightScalePlan),
}

/// Where a streamed load's file misses land, by its memory: the host maps
/// every bank record on both (streaming_words.seismic's map).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Placer {
    /// Across a link: a file miss lands into the host tier (`tier[e]`), which
    /// the CPU computes from and the GPU reads in place; the host promotes
    /// tier records into the bank on the copy engine, off every step's path,
    /// and the device copies a prompt group's seeds into it.
    Tier,
    /// Unified memory: there is no tier, and the host lands a file miss
    /// straight into a bank record, which the device reads where it lies.
    Bank,
}

impl Placer {
    /// A decode landing launch's threadgroups while it lands
    /// (`magnitude_kernels::land_groups`): where the bank places, the launch
    /// binds staging records; where the host tier places, none.
    pub fn land_groups(self) -> i32 {
        magnitude_kernels::land_groups(matches!(self, Self::Bank))
    }
}

/// Which of a bank's tiers (each its own granule pool) a holding lies in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BankTier {
    /// The bank's own records and tables.
    Bank,
    /// A linked host tier's records.
    Host,
}

impl BankTier {
    pub const COUNT: usize = 2;
    pub const ALL: [Self; Self::COUNT] = [Self::Bank, Self::Host];

    /// The tier's place in [`Self::ALL`], for what is kept per tier.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// A contract whose store the tier lies in, which claims against it are
    /// placed under: `DeviceOnly`'s, which on a unified device is `Shared`'s
    /// too, or `Shared`'s.
    pub const fn storage(self) -> seismic::Contract {
        match self {
            Self::Bank => seismic::Contract::DeviceOnly,
            Self::Host => seismic::Contract::Shared,
        }
    }

    /// The contract of the tier where shared ranges lie in the device's
    /// memory or not (`unified`): a bank the host writes in place and the
    /// device reads is `Upload` (so unified devices with a large device-local
    /// host-visible heap and a smaller host-cached shared heap, such as Strix
    /// Halo on Windows with a BIOS VGM carve-out, place the bank in the
    /// device-local heap first instead of exhausting the shared heap), one
    /// across a link `DeviceOnly`; a host tier is `Shared` (host-read by CPU
    /// sites).
    pub const fn contract_where(self, unified: bool) -> seismic::Contract {
        match (self, unified) {
            (Self::Bank, false) => seismic::Contract::DeviceOnly,
            (Self::Bank, true) => seismic::Contract::Upload,
            (Self::Host, _) => seismic::Contract::Shared,
        }
    }

    /// The contract of the tier on `executor`, from the rule
    /// (`DeviceTopology::shared_ranges_lie_in_device_memory`).
    pub fn contract(self, topology: &seismic::DeviceTopology, executor: &seismic::Executor) -> seismic::Contract {
        let unified = topology.shared_ranges_lie_in_device_memory(executor);
        match self {
            Self::Bank if unified && !topology.upload_covers_device_memory(executor) => {
                seismic::Contract::DeviceOnly
            }
            _ => self.contract_where(unified),
        }
    }

    /// [`Self::contract`] on `device`.
    pub fn contract_on(self, device: &seismic::Device) -> seismic::Contract {
        self.contract(device.topology(), device.info())
    }
}

/// What a device gives an expert bank: the backend its launches are, how
/// it makes the native allocations its records pools' blocks are
/// (`seismic::Limits::allocations`), and the host tier beside it. Made by
/// planning alone (`planning::bank_substrate`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankSubstrate {
    pub(in crate::planning) backend: seismic::BackendName,
    pub(in crate::planning) allocations: seismic::NativeAllocations,
    pub(in crate::planning) host: HostTier,
    /// Whether the opened/target device exposes a distinct side queue for
    /// async transfers / fill DMA beside compute (`Executor::has_side_queue`).
    pub(in crate::planning) has_side_queue: bool,
    /// Whether the target device is scheduled by Windows WDDM VidSch
    /// (`Executor::uses_wddm_scheduler`: true on both native Windows WDDM and
    /// WSL2 `/dev/dxg`).
    pub wddm_scheduler: bool,
    /// Upper bound on CPU site worker threads on the target machine, derived
    /// from the target's `Machine::site_worker_bound` / `StoredCpuSite::workers`.
    pub(in crate::planning) site_workers: u64,
    /// Whether unified `BankTier::Bank` record pools are host-visible
    /// (`Contract::Upload`: true on ReBAR/UMA devices whose `Upload` reaches
    /// device memory; false on non-ReBAR iGPUs whose carve-out is unmapped,
    /// falling back to `Contract::DeviceOnly` without host `Group::tier` views).
    pub mapped_bank: bool,
    /// Recorded-graph cost model of the target device (`PlannedDevice::graph_cost`).
    pub(in crate::planning) graph_cost: seismic::GraphCost,
}

impl BankSubstrate {
    pub fn new(
        backend: seismic::BackendName,
        allocations: seismic::NativeAllocations,
        host: HostTier,
    ) -> Self {
        Self {
            backend,
            allocations,
            host,
            has_side_queue: backend.fills_beside_compute(),
            wddm_scheduler: false,
            site_workers: 1,
            mapped_bank: matches!(host, HostTier::Unified(_)),
            graph_cost: seismic::GraphCost::None,
        }
    }

    pub fn with_graph_cost(mut self, graph_cost: seismic::GraphCost) -> Self {
        self.graph_cost = graph_cost;
        self
    }

    pub fn with_site_workers(mut self, site_workers: u64) -> Self {
        self.site_workers = site_workers.max(1);
        self
    }

    pub fn with_mapped_bank(mut self, mapped_bank: bool) -> Self {
        self.mapped_bank = matches!(self.host, HostTier::Unified(_)) && mapped_bank;
        self
    }

    /// Contract used for `bank_stores` (`BankAllocation::Records { tier: BankTier::Bank }`).
    pub const fn bank_contract(&self) -> seismic::Contract {
        match (self.host, self.mapped_bank) {
            (HostTier::Unified(_), true) => seismic::Contract::Upload,
            (HostTier::Linked, _) | (HostTier::Unified(_), false) => seismic::Contract::DeviceOnly,
        }
    }
}

/// How a bank's misses are held on its device beside the bank, where its
/// device storage and host RAM differ or are one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostTier {
    /// Host RAM a discrete device reads over its link, a tier of its own,
    /// its records in a granule pool of host storage: the host lands every
    /// file miss into it, a step serves a miss from its records, and the
    /// host promotes the records the ranking keeps into the bank on the copy
    /// engine (`watcher::promotions`).
    Linked,
    /// Unified memory (Metal's, an integrated CUDA device's such as
    /// GB10's): device storage is host RAM, so the bank is the one store.
    /// Every file miss lands straight into a bank record, which the device
    /// reads at the bank's own bandwidth, placed by the map write alone:
    /// the host reads it into staging and the device's landing launch
    /// converts it in place (`experts::landing`); there is no tier. Where
    /// the device parks ([`Parking`]) sets how soon the host learns a
    /// converted record's staging is free.
    Unified(Parking),
}

/// Where the device waits for the host (`seismic::BackendName::parks_in_kernels`),
/// and so when the host sees what a running submission stored: inside its
/// kernels (Metal, CUDA), where host and device see each other's stores as
/// they land; or at submission boundaries (Vulkan), where the device's
/// stores are the host's only once its submission ends, past the park that
/// waits on every entry of a landing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parking {
    InKernels,
    AtBoundaries,
}

impl Parking {
    /// Where `backend`'s device parks.
    pub fn of(backend: seismic::BackendName) -> Self {
        match backend.parks_in_kernels() {
            true => Self::InKernels,
            false => Self::AtBoundaries,
        }
    }
}

impl HostTier {
    /// Where a file miss lands.
    pub const fn placer(self) -> Placer {
        match self {
            Self::Linked => Placer::Tier,
            Self::Unified(_) => Placer::Bank,
        }
    }

    /// The contract of `tier`'s records.
    pub const fn contract(self, tier: BankTier) -> seismic::Contract {
        tier.contract_where(matches!(self, Self::Unified(_)))
    }
}

impl BankAllocation {
    /// Physical storage demanded by this allocation at its load beside a
    /// host tier held as `host`: a records region's none (its pool's
    /// granules are charged by the records committed, not by its layout).
    pub fn storage_demand(&self, host: HostTier) -> Result<ClaimDemand, String> {
        Ok(match self {
            Self::Shared { element, extents } | Self::Words { element, extents } | Self::Protocol { element, extents } => {
                ClaimDemand { shared: representation_bytes(*element, extents)?, ..ClaimDemand::default() }
            }
            Self::SharedRecords { extents, slot_bytes, .. } => {
                let count = extents.first().copied().unwrap_or(0);
                let bytes = count.checked_mul(*slot_bytes).ok_or_else(|| "shared records bytes overflow".to_owned())?;
                ClaimDemand { shared: bytes, ..ClaimDemand::default() }
            }
            Self::Device { element, extents } => ClaimDemand { device: representation_bytes(*element, extents)?, ..ClaimDemand::default() },
            Self::Imported(scale) => ClaimDemand { device: scale.resident_bytes, ..ClaimDemand::default() },
            Self::Records { .. } => ClaimDemand::default(),
            Self::Lent { tier, element, extents, .. } => {
                let bytes = representation_bytes(*element, extents)?;
                match (*tier, host.contract(*tier)) {
                    (BankTier::Host, _) => ClaimDemand { host: bytes, ..ClaimDemand::default() },
                    (_, seismic::Contract::DeviceOnly) => ClaimDemand { device: bytes, ..ClaimDemand::default() },
                    (_, seismic::Contract::Upload) => ClaimDemand { upload: bytes, ..ClaimDemand::default() },
                    _ => ClaimDemand { shared: bytes, ..ClaimDemand::default() },
                }
            }
        })
    }

    /// What the allocation is charged at its load beside `host`
    /// ([`Self::storage_demand`]).
    pub fn charged_bytes(&self, host: HostTier) -> Result<u64, String> {
        self.storage_demand(host)?.checked_bytes()
            .ok_or_else(|| "bank allocation bytes overflow".to_owned())
    }
}

/// A bank's allocations by what holds each (`ExpertBankPlan::layout`): the
/// plan's of each, and the bank's tensors it allocates from them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BankLayout<T> {
    pub load: LoadAllocations<T>,
    pub groups: Vec<GroupAllocations<T>>,
    pub layers: Vec<LayerAllocations<T>>,
    /// One unified byte-typed staging buffer per routed tensor (`RecordForm`),
    /// shared across every quant/shape staging pool of that tensor kind.
    pub staging: RecordTensors<T>,
    /// Optional dedicated `DeviceOnly` raw staging buffers per routed tensor
    /// (`CONVERTER_SLOTS = 2` byte-disjoint `[stage_records, ...]` halves) for
    /// discrete CUDA CE DMA H2D -> VRAM-local `routed_round`, sized to the
    /// smallest batch reaching the measured H2D link plateau within at most
    /// one settled expert slot's VRAM budget.
    pub vram_stage: Option<RecordTensors<T>>,
    /// Each group's host tier record tensors, where the bank has a tier
    /// (`ExpertBankPlan::host`).
    pub host: Option<Vec<RecordTensors<T>>>,
    /// Each lender's lent records, a tensor of each of its routed tensors
    /// (`BankAllocation::Lent`): the bank's lender's, then a linked host
    /// tier's where the conveyor lies there.
    pub lent: Vec<RecordTensors<T>>,
}

/// The load's words: whether the group being encoded is resident, the tier
/// and seed lists' grids and staged copies, and its scratch rounds' grids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadAllocations<T> {
    pub resident: T,
    pub tier_grid: T,
    pub tier_staged: T,
    pub seed_grid: T,
    pub seed_staged: T,
    pub grids: T,
    /// Constant `[1]` `i32` window indices (`0..P`), one allocation per window.
    pub window: Vec<T>,
}

/// The placed parts' words (`BankPart::placed`) of a count of chain places
/// (`ExpertBankPlan::placed`): each place's step, every place's scratch
/// flags, and each streamed layer's group reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacedAllocations<T> {
    pub places: u64,
    /// Each place's step words, an allocation of its own: the first streamed
    /// layer's front of a place writes them (`routed_step`) while another
    /// place's fill, on the fill queue where it runs beside compute, reads
    /// its own, so no place's front orders after another's fill.
    pub step: Vec<T>,
    pub flags: T,
    pub layers: Vec<PlacedLayer<T>>,
}

/// A streamed layer's placed words: its group reads of every record's
/// places.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacedLayer<T> {
    pub group_reads: T,
}

impl<T> PlacedAllocations<T> {
    /// Every allocation.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.step
            .iter()
            .chain([&self.flags])
            .chain(self.layers.iter().map(|layer| &layer.group_reads))
    }

    /// The allocations of what `make` makes of each.
    pub fn try_map<U, E>(&self, mut make: impl FnMut(&T) -> Result<U, E>) -> Result<PlacedAllocations<U>, E> {
        Ok(PlacedAllocations {
            places: self.places,
            step: self.step.iter().map(&mut make).collect::<Result<Vec<_>, E>>()?,
            flags: make(&self.flags)?,
            layers: self
                .layers
                .iter()
                .map(|layer| {
                    Ok(PlacedLayer { group_reads: make(&layer.group_reads)? })
                })
                .collect::<Result<Vec<_>, E>>()?,
        })
    }
}

/// A group's record tensor of each routed tensor, its map and its commits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupAllocations<T> {
    pub records: RecordTensors<T>,
    /// Every member layer's map, end to end (`BankPart::Map`).
    pub map: T,
    pub commits: T,
}

/// A layer's per-expert scale of each stack that has one, and its words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerAllocations<T> {
    pub expert_scales: RecordTensors<Option<T>>,
    /// The tier map, where the bank has a host tier (`BankPart::TierMap`).
    pub tier: Option<T>,
    /// The file and scratch kinds' tables (`BankPart::FileTable`,
    /// `ScratchTable`).
    pub file: T,
    pub scratch: T,
    pub routing: T,
    /// The key records (`BankPart::Keys`).
    pub keys: T,
    /// The front ring (`BankPart::Front`).
    pub front: T,
    /// The policy words (`BankPart::Policy`).
    pub policy: T,
    /// The CPU site's words and buffers, where the layer has a CPU site
    /// (`ExpertBankPlan::sited`).
    pub sited: Option<SiteAllocations<T>>,
    /// Its decode landing launch's landing list (`BankPart::LandingList`),
    /// and each scratch round's (`BankPart::RoundList`): the layer's own, so
    /// a step's round at the next layer, which launches before the host
    /// appends for it there, finds no entry of this layer's under its head.
    pub landing: T,
    /// Its decode landing launch's grid (`BankPart::LandGrid`).
    pub land_grid: T,
    pub rounds: Vec<T>,
    /// Its scratch request's tier and seed lists (`BankPart::TierList`,
    /// `SeedList`): each layer's own, so a list a step's copy at the layer
    /// launches on was written for the layer.
    pub tiered: T,
    pub seeds: T,
    /// Host-shared `[experts_l]` `i32` window slot tables (`BankPart::WindowTable`), one per window.
    pub windows: Vec<T>,
}

/// A streamed layer's CPU site's words and buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SiteAllocations<T> {
    pub table: T,
    pub rows: T,
    pub output: T,
}

impl<T> SiteAllocations<T> {
    fn iter(&self) -> impl Iterator<Item = &T> {
        [&self.table, &self.rows, &self.output].into_iter()
    }

    fn try_map<U, E>(&self, make: &mut impl FnMut(&T) -> Result<U, E>) -> Result<SiteAllocations<U>, E> {
        Ok(SiteAllocations {
            table: make(&self.table)?,
            rows: make(&self.rows)?,
            output: make(&self.output)?,
        })
    }
}

impl<T> BankLayout<T> {
    /// Every allocation.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.owned().into_iter().map(|(_, allocation)| allocation)
    }

    /// Every allocation with the part of the bank that owns it.
    pub fn owned(&self) -> Vec<(&'static str, &T)> {
        let Self {
            load:
                LoadAllocations {
                    resident,
                    tier_grid,
                    tier_staged,
                    seed_grid,
                    seed_staged,
                    grids,
                    window,
                },
            groups,
            layers,
            staging,
            vram_stage,
            host,
            lent,
        } = self;
        let mut owned = vec![("load: resident words", resident)];
        owned.extend([
            ("load: tier grid", tier_grid),
            ("load: tier staged list", tier_staged),
            ("load: seed grid", seed_grid),
            ("load: seed staged list", seed_staged),
            ("load: grids", grids),
        ]);
        owned.extend(window.iter().map(|w| ("load: window", w)));
        for GroupAllocations { records, map, commits } in groups {
            owned.extend(records.iter().map(|(_, records)| ("group: records", records)));
            owned.extend([("group: map", map), ("group: commits", commits)]);
        }
        for LayerAllocations { expert_scales, tier, file, scratch, front, routing, keys, policy, sited, landing, land_grid, rounds, tiered, seeds, windows } in layers {
            owned.extend(expert_scales.iter().filter_map(|(_, scale)| scale.as_ref()).map(|scale| ("layer: expert scales", scale)));
            owned.extend(tier.iter().map(|tier| ("layer: tier words", tier)));
            owned.extend([
                ("layer: file words", file),
                ("layer: scratch words", scratch),
                ("layer: front ring", front),
                ("layer: routing records", routing),
                ("layer: policy", policy),
                ("layer: key records", keys),
            ]);
            owned.extend(sited.iter().flat_map(SiteAllocations::iter).map(|site| ("layer: CPU site", site)));
            owned.extend([("layer: landing list", landing), ("layer: landing grid", land_grid)]);
            owned.extend(rounds.iter().map(|list| ("layer: round landing lists", list)));
            owned.extend([("layer: tier list", tiered), ("layer: seeds", seeds)]);
            owned.extend(windows.iter().map(|w| ("layer: window table", w)));
        }
        owned.extend(staging.iter().map(|(_, pool)| ("staging", pool)));
        owned.extend(vram_stage.iter().flat_map(|stage| stage.iter().map(|(_, pool)| ("vram stage", pool))));
        owned.extend(host.iter().flatten().flat_map(|tier| tier.iter().map(|(_, records)| ("host tier", records))));
        owned.extend(lent.iter().flat_map(|lent| lent.iter().map(|(_, records)| ("lent records", records))));
        owned
    }

    /// The layout of what `make` makes of each allocation.
    pub fn try_map<U, E>(&self, mut make: impl FnMut(&T) -> Result<U, E>) -> Result<BankLayout<U>, E> {
        fn each<T, U, E>(values: &RecordTensors<T>, make: &mut impl FnMut(&T) -> Result<U, E>) -> Result<RecordTensors<U>, E> {
            values.as_ref().try_map(|_, value| make(value))
        }
        fn optional<T, U, E>(
            values: &RecordTensors<Option<T>>,
            make: &mut impl FnMut(&T) -> Result<U, E>,
        ) -> Result<RecordTensors<Option<U>>, E> {
            values.as_ref().try_map(|_, value| value.as_ref().map(&mut *make).transpose())
        }
        let load = &self.load;
        let load = LoadAllocations {
            resident: make(&load.resident)?,
            tier_grid: make(&load.tier_grid)?,
            tier_staged: make(&load.tier_staged)?,
            seed_grid: make(&load.seed_grid)?,
            seed_staged: make(&load.seed_staged)?,
            grids: make(&load.grids)?,
            window: load.window.iter().map(&mut make).collect::<Result<Vec<_>, E>>()?,
        };
        let mut groups = Vec::with_capacity(self.groups.len());
        for group in &self.groups {
            groups.push(GroupAllocations {
                records: each(&group.records, &mut make)?,
                map: make(&group.map)?,
                commits: make(&group.commits)?,
            });
        }
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            layers.push(LayerAllocations {
                expert_scales: optional(&layer.expert_scales, &mut make)?,
                tier: layer.tier.as_ref().map(&mut make).transpose()?,
                file: make(&layer.file)?,
                scratch: make(&layer.scratch)?,
                routing: make(&layer.routing)?,
                keys: make(&layer.keys)?,
                front: make(&layer.front)?,
                policy: make(&layer.policy)?,
                sited: layer.sited.as_ref().map(|sited| sited.try_map(&mut make)).transpose()?,
                landing: make(&layer.landing)?,
                land_grid: make(&layer.land_grid)?,
                rounds: layer.rounds.iter().map(&mut make).collect::<Result<Vec<_>, E>>()?,
                tiered: make(&layer.tiered)?,
                seeds: make(&layer.seeds)?,
                windows: layer.windows.iter().map(&mut make).collect::<Result<Vec<_>, E>>()?,
            });
        }
        let staging = each(&self.staging, &mut make)?;
        let vram_stage = match &self.vram_stage {
            Some(stage) => Some(each(stage, &mut make)?),
            None => None,
        };
        let host = match &self.host {
            Some(tiers) => Some(tiers.iter().map(|tier| each(tier, &mut make)).collect::<Result<Vec<_>, E>>()?),
            None => None,
        };
        let lent = self.lent.iter().map(|lent| each(lent, &mut make)).collect::<Result<Vec<_>, E>>()?;
        Ok(BankLayout {
            load,
            groups,
            layers,
            staging,
            vram_stage,
            host,
            lent,
        })
    }
}

/// Double-buffered slot count for the discrete prefill VRAM raw-staging buffer
/// (`BankLayout::vram_stage`) and `CudaPrefillConverter`.
pub const PREFILL_STAGE_SLOTS: u64 = 2;

impl ExpertBankPlan {
    /// The element and extents of `part` of streamed layer `layer` (an
    /// index of [`Self::layers`]): what its graph ports declare and its
    /// allocation ([`Self::layout`]) holds, a placed part's for each of the
    /// bank's places, end to end.
    pub fn part_shape(&self, layer: usize, part: BankPart) -> Result<(Element, Vec<u64>), String> {
        self.shape_of(layer, part, || self.binding(layer))
    }

    /// Every part streamed layer `layer` holds ([`BankPart::every`]), with
    /// its element and extents ([`Self::part_shape`]).
    pub(crate) fn held_parts(&self, layer: usize) -> Result<Vec<(BankPart, Element, Vec<u64>)>, String> {
        // A layer's binding is derived once for all its parts.
        let binding = self.binding(layer)?;
        let mut parts = Vec::new();
        for part in BankPart::every(self.window_rounds()) {
            if let Some((element, extents)) = self.held_shape(layer, part, || Ok(binding))? {
                parts.push((part, element, extents));
            }
        }
        Ok(parts)
    }

    /// [`Self::part_shape`] with the layer's binding from `binding`, called
    /// only for the parts that read it: a placed part's shape is bound at
    /// every run of every step (`ExpertBank::placed`), and deriving the
    /// binding (its floor, which lays out the scratch) there costs
    /// milliseconds a step; [`Self::layout`], which reads it of every part,
    /// derives it once a layer. A part the layer does not hold is an error.
    fn shape_of(
        &self,
        layer: usize,
        part: BankPart,
        binding: impl Fn() -> Result<BankBinding, String>,
    ) -> Result<(Element, Vec<u64>), String> {
        self.held_shape(layer, part, binding)?
            .ok_or_else(|| format!("bank part {part:?} is not held by streamed layer {layer}"))
    }

    /// [`Self::shape_of`], none of a part the layer does not hold: a host
    /// tier's of a bank without one, a CPU site's of a layer without one,
    /// staging where the device places, a round's landing list past its rounds,
    /// a record part of a kind its record lacks.
    fn held_shape(
        &self,
        layer: usize,
        part: BankPart,
        binding: impl Fn() -> Result<BankBinding, String>,
    ) -> Result<Option<(Element, Vec<u64>)>, String> {
        let words = |count: u64| Ok(Some((Element::i32(), vec![count])));
        match part {
            BankPart::Step => words(constants::STEP_WORDS),
            BankPart::SlotMap => Ok(Some((Element::i32(), vec![self.layers()[layer].experts, constants::MAP_WORDS]))),
            BankPart::GroupReads => words(self.layers()[layer].experts),
            // The load's flags of each place, which every layer's request
            // counts into in turn: the widest layer's.
            BankPart::ScratchFlags => words(self.widest().get()),
            BankPart::FileTable => Ok(Some((Element::i32(), binding()?.words.file().extents().to_vec()))),
            BankPart::ScratchTable => Ok(Some((Element::i32(), binding()?.words.scratch().extents().to_vec()))),
            BankPart::Front => Ok(Some((Element::i32(), vec![binding()?.words.ring_words()]))),
            BankPart::Routing => {
                let words = binding()?.words;
                Ok(Some((Element::i32(), vec![words.flight, words.routing_words()])))
            }
            BankPart::Keys => {
                let binding = binding()?;
                Ok(Some((Element::i32(), vec![binding.words.flight, constants::VERIFY_ROWS, binding.experts])))
            }
            BankPart::Map => Ok(Some((Element::i32(), vec![self.group_experts(self.layers()[layer].group), constants::MAP_WORDS]))),
            BankPart::TierMap | BankPart::Tier { .. } if !self.tiered() => Ok(None),
            BankPart::TierMap => words(self.layers()[layer].experts),
            BankPart::SiteTable | BankPart::SiteRows | BankPart::SiteOutput if !self.sited(layer) => Ok(None),
            BankPart::SiteTable => Ok(Some((Element::i32(), binding()?.words.site().extents().to_vec()))),
            // A slot's rows: every decode class's, so a slot's row m lies
            // where it does for every class (the experts' width H, of the
            // down matrix `[H, F]`); and its answer's, the weighted sum of
            // the CPU's choices of each row.
            BankPart::SiteRows | BankPart::SiteOutput => {
                let binding = binding()?;
                Ok(Some((Element::f32(), vec![binding.words.site().slots(), constants::VERIFY_ROWS, binding.record.down.matrix[0]])))
            }
            BankPart::Tier { kind } => {
                let record = binding()?.record;
                Ok(record
                    .get(kind)
                    .map(|tensor| tensor.resident_tensor(self.host_extent(self.layers()[layer].group)))
                    .map(|(element, extents)| (element, extents.to_vec())))
            }
            BankPart::Resident => words(1),
            BankPart::Policy => words(constants::POLICY_WORDS),
            BankPart::Commits => words(binding()?.records),
            BankPart::Conveyor { kind } => {
                let binding = binding()?;
                Ok(binding.record.get(kind).map(|tensor| tensor.stored_tensor(binding.conveyor)).map(|(element, extents)| (element, extents.to_vec())))
            }
            BankPart::Scratch { kind } => {
                let binding = binding()?;
                Ok(binding.record.get(kind).map(|tensor| tensor.resident_tensor(self.layer_window(layer))).map(|(element, extents)| (element, extents.to_vec())))
            }
            BankPart::Staging { .. } if self.placer() != Placer::Bank => Ok(None),
            BankPart::Staging { kind } => {
                let binding = binding()?;
                Ok(binding.record.get(kind).map(|tensor| tensor.stored_tensor(binding.staging)).map(|(element, extents)| (element, extents.to_vec())))
            }
            BankPart::LandingList => words(binding()?.words.landing_words()),
            BankPart::LandGrid => words(3),
            BankPart::RoundList { round } if u64::from(round) < self.window_rounds() => words(self.round_list_words()),
            BankPart::RoundList { .. } => Ok(None),
            BankPart::TierList | BankPart::SeedList | BankPart::TierStaged | BankPart::SeedStaged => words(self.expert_list_words()),
            BankPart::TierGrid | BankPart::SeedGrid => words(3),
            BankPart::ScratchGrids => Ok(Some((Element::i32(), vec![self.window_rounds(), 3]))),
            BankPart::Window => words(1),
            BankPart::WindowTable => words(self.layers()[layer].experts),
        }
    }

    /// Every allocation the bank holds whatever places a group holds, by
    /// what holds it: the one list `ExpertBank::open` allocates and the plan
    /// charges ([`Self::bytes`]) beside the floor's placed words
    /// ([`Self::placed`]). Each word part the host writes or reads is host-shared (each
    /// layer's scratch table as protocol words, whose cross-queue order is
    /// the exchange's), the
    /// device's own grids and staged lists its own; each group's record
    /// tensors are regions of its slab store in the bank's granule pool
    /// ([`Self::regions`]), a record a granule; each layer's per-expert
    /// scales are imported as its resident stacks plan them; the staging
    /// pools are host-shared; a linked host tier's record tensors are
    /// regions of each group's slab store in the tier's own pool, which
    /// opens at its floor ([`Self::host_records`] at no host slots), empty,
    /// and the bank grows to its load-time size ([`Self::host_slots`])
    /// beside its fill, each slot filled as it joins
    /// (`ExpertBank::back_host`). The lender's lent records, which a
    /// prompt group's scratch and conveyor lie in (no expert memory is held
    /// for prefill or decode alone), are contiguous allocations of their
    /// own ([`BankAllocation::Lent`]).
    pub fn layout(&self) -> Result<BankLayout<BankAllocation>, String> {
        let bindings = (0..self.layers().len()).map(|layer| self.binding(layer)).collect::<Result<Vec<_>, _>>()?;
        let shape = |layer: usize, part: BankPart| self.shape_of(layer, part, || Ok(bindings[layer]));
        let words = |layer: usize, part: BankPart| {
            let (element, extents) = shape(layer, part)?;
            Ok::<_, String>(BankAllocation::Words { element, extents })
        };
        // The words only the device writes and reads (the launch grids
        // the device writes, the lists it stages): the device's own, so its
        // many readers read no host memory.
        let device = |layer: usize, part: BankPart| {
            let (element, extents) = shape(layer, part)?;
            Ok::<_, String>(BankAllocation::Device { element, extents })
        };
        let groups = self
            .groups()
            .iter()
            .enumerate()
            .map(|(index, group)| {
                let first = group.layers[0];
                Ok(GroupAllocations {
                    records: group.record.map(|kind, _| BankAllocation::Records { tier: BankTier::Bank, group: index, kind }),
                    map: words(first, BankPart::Map)?,
                    commits: words(first, BankPart::Commits)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let layers = self
            .layers()
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                let is_rep = index == self.stack_representative(layer.physical_stack);
                Ok(LayerAllocations {
                    expert_scales: layer
                        .resident
                        .as_ref()
                        .map(|_, plan| is_rep.then(|| plan.scale.clone().map(BankAllocation::Imported)).flatten()),
                    tier: (self.tiered() && is_rep).then(|| words(index, BankPart::TierMap)).transpose()?,
                    file: words(index, BankPart::FileTable)?,
                    scratch: {
                        let (element, extents) = shape(index, BankPart::ScratchTable)?;
                        BankAllocation::Protocol { element, extents }
                    },
                    routing: words(index, BankPart::Routing)?,
                    keys: words(index, BankPart::Keys)?,
                    front: words(index, BankPart::Front)?,
                    policy: words(index, BankPart::Policy)?,
                    sited: self
                        .sited(index)
                        .then(|| {
                            Ok::<_, String>(SiteAllocations {
                                table: words(index, BankPart::SiteTable)?,
                                rows: words(index, BankPart::SiteRows)?,
                                output: words(index, BankPart::SiteOutput)?,
                            })
                        })
                        .transpose()?,
                    landing: words(index, BankPart::LandingList)?,
                    land_grid: device(index, BankPart::LandGrid)?,
                    rounds: (0..self.rounds())
                        .map(|lane| {
                            let round = u8::try_from(lane % self.window_rounds()).map_err(|_| "scratch rounds exceed u8")?;
                            words(index, BankPart::RoundList { round })
                        })
                        .collect::<Result<Vec<_>, String>>()?,
                    tiered: words(index, BankPart::TierList)?,
                    seeds: words(index, BankPart::SeedList)?,
                    windows: (0..self.windows()).map(|_| words(index, BankPart::WindowTable)).collect::<Result<Vec<_>, String>>()?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let load = LoadAllocations {
            resident: words(0, BankPart::Resident)?,
            tier_grid: device(0, BankPart::TierGrid)?,
            tier_staged: device(0, BankPart::TierStaged)?,
            seed_grid: device(0, BankPart::SeedGrid)?,
            seed_staged: device(0, BankPart::SeedStaged)?,
            grids: device(0, BankPart::ScratchGrids)?,
            window: (0..self.windows()).map(|_| device(0, BankPart::Window)).collect::<Result<Vec<_>, String>>()?,
        };
        let staging = self.unified_staging_allocations(self.paths)?;
        let vram_stage = self.vram_stage_allocations()?;
        let host = self.tiered().then(|| {
            self.groups()
                .iter()
                .enumerate()
                .map(|(index, group)| group.record.map(|kind, _| BankAllocation::Records { tier: BankTier::Host, group: index, kind }))
                .collect::<Vec<_>>()
        });
        // Each lender's lent records: the bank's lender's, and a linked
        // tier's where the conveyor lies there.
        let group = self.lender_group();
        let lent = [(BankTier::Bank, self.lent(group)), (BankTier::Host, self.host_lent(group))]
            .into_iter()
            .filter(|&(_, lent)| lent > 0)
            .map(|(tier, lent)| {
                self.groups()[group].record.map(|kind, tensor| BankAllocation::Lent {
                    tier,
                    group,
                    kind,
                    element: tensor.resident,
                    extents: vec![lent, tensor.matrix[0], tensor.matrix[1]],
                })
            })
            .collect::<Vec<_>>();
        Ok(BankLayout {
            load,
            groups,
            layers,
            staging,
            vram_stage,
            host,
            lent,
        })
    }

    /// Derive `(stage_records, per_carrier_half_bytes)` for the fixed-lifetime
    /// double-buffered (`CONVERTER_SLOTS = 2`) discrete CUDA CE DMA H2D VRAM
    /// raw stage, or `None` (zero staging charge, SM-pull fallback) when:
    /// - disabled (non-CUDA, unified memory, whole-resident, or tight-VRAM
    ///   `ceiling < 32`),
    /// - measured link/device rates (`self.prefill_stage`) are missing,
    /// - even `k = 1` exceeds one settled expert slot (`slot_bytes()`), or
    /// - `H2D_service (with HostTier CE contention) + VRAM_local_convert` does
    ///   not materially beat measured host-mapped `SM_pull_service`.
    ///
    /// Admitted for streamed banks (`!self.whole() && !self.resident`) even
    /// when `self.may_hold_homes()` is true: an elastic bank that starts
    /// partial (under competing desktop VRAM or long-context KV) or shrinks
    /// during prefill still streams cold experts and needs CE DMA H2D instead
    /// of falling back to 2.6× slower SM-pull, while its aligned double-buffer
    /// footprint stays strictly within one settled slot (`slot_bytes()`).
    pub fn vram_stage_half_bytes(&self) -> Result<Option<(u64, RecordTensors<u64>)>, String> {
        self.vram_stage_half_bytes_at(self.whole() || self.resident)
    }

    pub(crate) fn vram_stage_half_bytes_at(
        &self,
        whole: bool,
    ) -> Result<Option<(u64, RecordTensors<u64>)>, String> {
        if !self.tier_copy_dma()
            || self.backend() != seismic::BackendName::Cuda
            || whole
            || self.ceiling < 32
        {
            return Ok(None);
        }
        let Some(rates) = self.prefill_stage else {
            return Ok(None);
        };
        let round_records = self.round_records();
        if round_records == 0 {
            return Ok(None);
        }
        let (staging_pools, _) = self.staging_pools();
        let form = self.form();
        let mut typical_expert_bytes = 0u64;
        let mut max_expert_bytes = 0u64;
        let carrier_stats = form.each(|kind| {
            let mut min_rb = u64::MAX;
            let mut max_rb = 0u64;
            let mut max_align = 4096u64;
            for pool in staging_pools.iter().filter(|p| form.carrier(p.kind) == kind) {
                let rb = pool.record_bytes()?;
                let (_, align) = seismic::Tensor::canonical_layout(
                    pool.source,
                    &[1, pool.matrix[0], pool.matrix[1]],
                )
                .map_err(|error| format!("vram stage layout: {error}"))?;
                min_rb = min_rb.min(rb);
                max_rb = max_rb.max(rb);
                max_align = max_align.max(align.max(1));
            }
            if min_rb == u64::MAX {
                min_rb = 0;
            }
            typical_expert_bytes = typical_expert_bytes
                .checked_add(min_rb)
                .ok_or("vram stage typical expert bytes overflow")?;
            max_expert_bytes = max_expert_bytes
                .checked_add(max_rb)
                .ok_or("vram stage max expert bytes overflow")?;
            Ok::<_, String>((max_rb, max_align))
        })?;
        if typical_expert_bytes == 0 || max_expert_bytes == 0 {
            return Ok(None);
        }
        // Budget cap: largest `k` in `1..=round_records` whose exact aligned
        // double-buffered charge `2 * sum(align_up(k * max_rb, max_align))`
        // fits within one settled expert slot (`slot_bytes()`), preserving
        // decode VRAM residency by construction.
        let slot_budget = self.slot_bytes()?;
        let carriers: Vec<(u64, u64)> = carrier_stats.iter().map(|(_, &pair)| pair).collect();
        let Some(budget_records) = largest_aligned_stage_records(round_records, slot_budget, &carriers) else {
            return Ok(None);
        };
        // Link plateau floor: smallest `k` in `1..=round_records` reaching
        // >= 95% of the measured CE DMA H2D asymptotic bandwidth (`1 / spb`)
        // for `typical_expert_bytes`.
        let h2d_spb = rates.h2d.seconds_per_byte();
        let sm_spb = rates.sm_pull.seconds_per_byte();
        let vram_spb = rates.vram.seconds_per_byte();
        if !h2d_spb.is_finite()
            || h2d_spb <= 0.0
            || !sm_spb.is_finite()
            || sm_spb <= 0.0
            || !vram_spb.is_finite()
            || vram_spb <= 0.0
        {
            return Ok(None);
        }
        let plateau_records = (1..=round_records)
            .find(|&k| {
                let bytes = k.saturating_mul(typical_expert_bytes);
                let total = rates.h2d.seconds(bytes);
                let transfer = rates.h2d.transfer_seconds(bytes as f64);
                total > 0.0 && transfer >= 0.95 * total
            })
            .unwrap_or(round_records);
        let stage_records = plateau_records.min(budget_records).clamp(1, round_records);
        // Single-authority cost-model admission gate: enable CE DMA H2D staging
        // ONLY when `H2D_service (charging queued HostTier H2D contention on the
        // copy engine) + VRAM_local_convert (raw write + read)` materially beats
        // measured host-mapped `SM_pull_service`. Overlapping or marginal
        // estimates cleanly select SM-pull with 0 B VRAM charge.
        let batch_bytes = stage_records.saturating_mul(typical_expert_bytes);
        let host_share = (self.host_slots as f64 / self.widest().get().max(1) as f64).clamp(0.0, 1.0);
        if !prefill_stage_beats_sm_pull(rates, batch_bytes, host_share) {
            return Ok(None);
        }
        let halves = carrier_stats.try_map(|_, (max_rb, max_align)| {
            let half = stage_records
                .checked_mul(max_rb)
                .ok_or("vram stage half bytes overflow")?
                .next_multiple_of(max_align);
            Ok::<_, String>(half)
        })?;
        Ok(Some((stage_records, halves)))
    }

    fn vram_stage_allocations(&self) -> Result<Option<RecordTensors<BankAllocation>>, String> {
        self.vram_stage_allocations_at(self.whole() || self.resident)
    }

    fn vram_stage_allocations_at(
        &self,
        whole: bool,
    ) -> Result<Option<RecordTensors<BankAllocation>>, String> {
        let Some((_, halves)) = self.vram_stage_half_bytes_at(whole)? else {
            return Ok(None);
        };
        let allocs = halves.try_map(|_, half| {
            let total = PREFILL_STAGE_SLOTS
                .checked_mul(half)
                .ok_or("vram stage total bytes overflow")?;
            Ok::<_, String>(BankAllocation::Device {
                element: Element::i32(),
                extents: vec![total.div_ceil(4).max(1)],
            })
        })?;
        Ok(Some(allocs))
    }

    /// Physical device bytes of `BankLayout::vram_stage` (`0` when whole,
    /// non-CUDA, unified, unmeasured, or SM-pull fallback).
    pub(crate) fn vram_stage_bytes(&self) -> Result<u64, String> {
        self.vram_stage_bytes_at(self.whole() || self.resident)
    }

    /// [`Self::vram_stage_bytes`] evaluated for whether the bank is `whole`.
    pub(crate) fn vram_stage_bytes_at(&self, whole: bool) -> Result<u64, String> {
        let Some(allocs) = self.vram_stage_allocations_at(whole)? else {
            return Ok(0);
        };
        let mut total = 0u64;
        for (_, alloc) in allocs.iter() {
            let bytes = alloc.storage_demand(self.host())?.device;
            total = total
                .checked_add(bytes)
                .ok_or_else(|| "vram stage bytes overflow".to_owned())?;
        }
        Ok(total)
    }
}

/// Whether CE DMA H2D staging beats host-mapped SM-pull during prefill.
///
/// On discrete GPUs, CE DMA H2D runs asynchronously on the hardware Copy Engine
/// while SMs execute prefill compute (`routed_experts`, `attention_prefill`),
/// whereas SM-pull consumes SM cycles directly (`sm_pull_service`). CE staging
/// therefore wins whenever BOTH:
/// 1. VRAM-local conversion consumes strictly less SM time than SM-pull
///    (`vram_service < sm_pull_service`, freeing `sm_saved = sm_pull - vram`
///    on the SMs — naturally false on UMA where `vram ~= sm_pull`), AND
/// 2. Any extra time on the contended Copy Engine (`(ce_service - sm_pull).max(0)`)
///    is strictly less than the SM time freed (`ce_service < sm_pull + sm_saved`).
pub(super) fn prefill_stage_beats_sm_pull(
    rates: PrefillStageRates,
    batch_bytes: u64,
    host_share: f64,
) -> bool {
    let ce_contention = rates
        .stall_share
        .map_or(1.0, |s| s.contention_factor(host_share));
    let ce_service = rates.h2d.seconds(batch_bytes) * ce_contention;
    let vram_service = 2.0 * rates.vram.transfer_seconds(batch_bytes as f64);
    let sm_pull_service = rates.sm_pull.seconds(batch_bytes);
    ce_service.is_finite()
        && vram_service.is_finite()
        && sm_pull_service.is_finite()
        && ce_service > 0.0
        && vram_service > 0.0
        && sm_pull_service > 0.0
        && vram_service < sm_pull_service
        && ce_service < sm_pull_service + (sm_pull_service - vram_service)
}

/// Largest `k` in `1..=round_records` whose exact aligned double-buffered
/// (`2` halves) charge `2 * sum(align_up(k * max_rb, max_align))` fits within
/// `slot_budget`.
pub(super) fn largest_aligned_stage_records(
    round_records: u64,
    slot_budget: u64,
    carriers: &[(u64, u64)],
) -> Option<u64> {
    let aligned_total = |k: u64| -> Option<u64> {
        let mut sum = 0u64;
        for &(max_rb, max_align) in carriers {
            let half = k.checked_mul(max_rb)?.checked_next_multiple_of(max_align)?;
            sum = sum.checked_add(PREFILL_STAGE_SLOTS.checked_mul(half)?)?;
        }
        Some(sum)
    };
    (1..=round_records)
        .rev()
        .find(|&k| aligned_total(k).is_some_and(|bytes| bytes <= slot_budget))
}

impl ExpertBankPlan {

    /// The words from one instance of placed part `part` of `layer`
    /// (`BankPart::placed`, each a run of i32 words) to the next: its
    /// planned words rounded up to whole u64s, so every instance begins
    /// 8-byte aligned, as every host-shared word view the host accesses
    /// (`experts::Words`) is, whatever its words.
    pub fn place_stride(&self, layer: usize, part: BankPart) -> Result<u64, String> {
        if !part.placed() {
            return Err(format!("bank part {part:?} is not placed"));
        }
        let (_, extents) = self.part_shape(layer, part)?;
        Ok(extents.iter().product::<u64>().next_multiple_of(2))
    }

    /// The placed parts' words (`BankPart::placed`) of `places` chain places,
    /// at most the bank's: each instance the words of the part's planned
    /// shape at its stride ([`Self::place_stride`]), a group reads' each
    /// record's places, end to end, host-shared; each place's step words
    /// apart (`PlacedAllocations::step`). The load holds the floor's
    /// one place, and a group the places it holds
    /// (`ExpertBank::hold_places`).
    pub fn placed(&self, places: std::num::NonZeroU64) -> Result<PlacedAllocations<(Element, Vec<u64>)>, String> {
        if places.get() > self.places {
            return Err(format!("{places} chain places of a bank of {}", self.places));
        }
        let words = |layer: usize, part: BankPart| {
            let (element, _) = self.part_shape(layer, part)?;
            let words = self
                .place_stride(layer, part)?
                .checked_mul(part.instances(self.flights, places.get()))
                .ok_or("placed bank words overflow")?;
            Ok::<_, String>((element, vec![words]))
        };
        Ok(PlacedAllocations {
            places: places.get(),
            step: {
                let (element, _) = self.part_shape(0, BankPart::Step)?;
                let place = (element, vec![self.place_stride(0, BankPart::Step)?]);
                vec![place; usize::try_from(places.get()).map_err(|_| "chain places exceed the host")?]
            },
            flags: words(0, BankPart::ScratchFlags)?,
            layers: (0..self.layers().len())
                .map(|layer| Ok(PlacedLayer { group_reads: words(layer, BankPart::GroupReads)? }))
                .collect::<Result<Vec<_>, String>>()?,
        })
    }

    /// The placed parts' words of `places` chain places as the bank
    /// allocates them ([`Self::placed`]): host-shared.
    pub(super) fn placed_allocations(&self, places: std::num::NonZeroU64) -> Result<Vec<BankAllocation>, String> {
        let placed = self.placed(places)?;
        Ok(placed
            .iter()
            .map(|(element, extents)| BankAllocation::Words { element: *element, extents: extents.clone() })
            .collect())
    }

    /// The bytes the placed parts' words of `places` chain places are
    /// charged ([`Self::placed`]).
    pub fn placed_bytes(&self, places: std::num::NonZeroU64) -> Result<u64, String> {
        self.placed_demand(places)?.checked_bytes().ok_or_else(|| "placed bank bytes overflow".to_owned())
    }

    /// The physical demand of the placed parts' words of `places` places.
    pub fn placed_demand(&self, places: std::num::NonZeroU64) -> Result<ClaimDemand, String> {
        self.demand(self.placed_allocations(places)?.iter())
    }

    /// The physical storage demanded by the `places`-dependent per-layer
    /// bank parts (`BankPart::FileTable`, `ScratchTable`, `Routing`, `Keys`)
    /// at `places` chain places, using the exact same `RegionWords` and
    /// `BankAllocation` sizing as [`Self::layout`].
    pub fn places_storage_demand(&self, places: u64) -> Result<ClaimDemand, String> {
        let words = RegionWords {
            choices: self.table_choices(),
            rounds: self.rounds(),
            flight: self.flight_at(places),
            sites: self.site_slots(),
        };
        let file = BankAllocation::Words {
            element: Element::i32(),
            extents: words.file().extents().to_vec(),
        };
        let scratch = BankAllocation::Protocol {
            element: Element::i32(),
            extents: words.scratch().extents().to_vec(),
        };
        let routing = BankAllocation::Words {
            element: Element::i32(),
            extents: vec![words.flight, words.routing_words()],
        };
        let common = self.demand([&file, &scratch, &routing].into_iter())?;
        let mut total = ClaimDemand::default();
        for layer in self.layers() {
            let keys = BankAllocation::Words {
                element: Element::i32(),
                extents: vec![words.flight, constants::VERIFY_ROWS, layer.experts],
            };
            let keys_demand = keys.storage_demand(self.host())?;
            total = total
                .checked_plus(common)
                .and_then(|t| t.checked_plus(keys_demand))
                .ok_or_else(|| "bank places storage demand overflows".to_owned())?;
        }
        Ok(total)
    }

    /// The physical storage demanded by the `paths`-dependent layout
    /// allocations (`BankPart::Commits` for each group and all `staging`
    /// pools) at `paths`, using the exact same `BankAllocation` sizing as
    /// [`Self::layout`].
    pub fn paths_layout_demand(&self, paths: BankPaths) -> Result<ClaimDemand, String> {
        let mut total = ClaimDemand::default();
        for group in 0..self.groups().len() {
            let commits = BankAllocation::Words {
                element: Element::i32(),
                extents: vec![self.records_with_paths(group, paths)],
            };
            total = total
                .checked_plus(commits.storage_demand(self.host())?)
                .ok_or_else(|| "bank paths storage demand overflows".to_owned())?;
        }
        for (_, staging) in self.unified_staging_allocations(paths)?.iter() {
            total = total
                .checked_plus(staging.storage_demand(self.host())?)
                .ok_or_else(|| "bank staging storage demand overflows".to_owned())?;
        }
        Ok(total)
    }

    /// Bytes per staging record slot for `pool`: includes
    /// `ALIGNED_HEADROOM + ALIGNMENT` rounded up to `ALIGNMENT` on both
    /// `Placer::Tier` and `Placer::Bank` so every staging record lands 100%
    /// zero-bounce via `AlignedRange` (`ReadAlignment::AllowAlignedLead`).
    pub fn staging_slot_bytes(&self, pool: &super::StagingPool) -> Result<u64, String> {
        let base = pool.record_bytes()?;
        let headroom = seismic_io::ALIGNED_HEADROOM as u64 + seismic_io::ALIGNMENT;
        let padded = base
            .checked_add(headroom)
            .ok_or_else(|| "staging slot bytes overflow".to_owned())?;
        Ok(padded.next_multiple_of(seismic_io::ALIGNMENT))
    }

    /// Unified staging slot stride (bytes) for routed tensor `kind`: the
    /// maximum [`Self::staging_slot_bytes`] across every quant/shape staging
    /// pool of `kind`, aligned to both `seismic_io::ALIGNMENT` and every
    /// pool's canonical representation alignment so every quant form can bind
    /// a zero-copy strided view (`Tensor::carried_records`) over the same
    /// backing buffer.
    pub fn unified_staging_slot_bytes(&self, kind: RoutedTensor) -> Result<u64, String> {
        let (staging_pools, _) = self.staging_pools();
        let mut max_bytes = 0u64;
        let mut max_align = seismic_io::ALIGNMENT.max(4);
        for pool in staging_pools.iter().filter(|pool| pool.kind == kind) {
            max_bytes = max_bytes.max(self.staging_slot_bytes(pool)?);
            let (_, alignment) =
                seismic::Tensor::canonical_layout(pool.source, &[1, pool.matrix[0], pool.matrix[1]])
                    .map_err(|error| format!("{} staging layout: {error}", pool.source.name()))?;
            max_align = max_align.max(alignment.max(1));
        }
        Ok(max_bytes.next_multiple_of(max_align))
    }

    /// Slot count of the unified staging pool at `paths`: includes
    /// `ahead` hint records whenever at least one target (non-draft) layer
    /// exists; draft-only banks hold `demand_records()` only.
    pub fn unified_staging_records_with_paths(&self, paths: BankPaths) -> u64 {
        let has_target = self.layers().iter().any(|layer| !layer.is_draft());
        self.pool_staging_records_with_paths(has_target, paths)
    }

    /// Unified byte-typed staging allocations (one per routed tensor in
    /// [`Self::form`]), shared between [`Self::layout`] and
    /// [`Self::paths_layout_demand`] so memory budgeting and allocation have a
    /// single owner.
    fn unified_staging_allocations(&self, paths: BankPaths) -> Result<RecordTensors<BankAllocation>, String> {
        let records = self.unified_staging_records_with_paths(paths);
        self.form().each(|kind| {
            let slot_bytes = self.unified_staging_slot_bytes(kind)?;
            debug_assert!(slot_bytes.is_multiple_of(4));
            Ok(BankAllocation::SharedRecords {
                element: Element::i32(),
                extents: vec![records, slot_bytes / 4],
                slot_bytes,
            })
        })
    }
}
