use super::{BankGroup, BankLayers, ExpertBankPlan, HostTier, RecordForm, RecordTensor, RecordTensors, RoutedTensor};
use super::records::{decode_set, record_bytes, record_slab};
use seismic::Element;

/// A staging pool: records of one routed tensor in one stored form, which
/// demand reads land in and the fills convert from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingPool {
    pub kind: RoutedTensor,
    pub source: Element,
    pub matrix: [u64; 2],
}

impl StagingPool {
    /// The pool routed tensor `kind`'s records of `tensor` are staged in:
    /// one per routed tensor and stored form, so no two of a record's
    /// tensors share one.
    pub fn of(kind: RoutedTensor, tensor: RecordTensor) -> Self {
        Self {
            kind,
            source: tensor.source,
            matrix: tensor.matrix,
        }
    }

    /// One expert as stored: a record of the pool, and of its conveyor.
    pub fn record_bytes(&self) -> Result<u64, String> {
        record_bytes(self.source, self.matrix)
    }
}

/// The group whose bottom `records` records carry the conveyor, which a
/// prompt group holds for its life and returns empty: records of the store
/// the host reads files into ([`ConveyorCarrier`]), which the group's
/// floor commits, so no resize retires them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lender {
    pub group: usize,
    pub records: u64,
}

/// Whose records carry the conveyor (`ConveyorPlan`), which the host reads
/// a prompt group's cold experts into and the rounds convert from in
/// place: the store the host addresses, by how the bank's misses are held
/// ([`HostTier`]). On unified memory the one store's bank records; beside a
/// discrete device the host tier's records, which the device reads over
/// the link, never its own memory. No other carrier exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConveyorCarrier {
    Bank(Lender),
    HostTier(Lender),
}

impl ConveyorCarrier {
    /// The lender, whichever store it lends from.
    pub fn lender(self) -> Lender {
        match self {
            Self::Bank(lender) | Self::HostTier(lender) => lender,
        }
    }
}

/// Where each staging pool's conveyor lies: `records` records of its stored
/// form at `offsets[pool]` bytes into the lender's lent records of its
/// routed tensor's carrier (`RecordForm::carrier`), all pools one tensor
/// carries sharing the same bytes from offset 0 (like [`ScratchLayout`]),
/// the conveyors in each reaching `bytes` of it
/// (`BankStructure::conveyor_layout`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConveyorLayout {
    pub records: u64,
    pub offsets: Vec<u64>,
    pub bytes: RecordTensors<u64>,
}

/// A scratch form: records of routed tensor `kind` in one resident form of
/// `matrix`, which the layers of that form read cold experts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchForm {
    pub kind: RoutedTensor,
    pub resident: Element,
    pub matrix: [u64; 2],
}

/// Where each scratch form's view lies: `experts[f]` records of form `f` at
/// `offsets[f]` bytes into the lender's lent records of its routed tensor, the
/// views of each tensor reaching `bytes` of it (on the one store past the
/// conveyor there) ([`ExpertBankPlan::scratch`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScratchLayout {
    pub experts: Vec<u64>,
    pub offsets: Vec<u64>,
    pub bytes: RecordTensors<u64>,
}

/// Who lends the scratch, its lent records (on the one store the
/// conveyor's too), the first record index a prompt group's seeds may address
/// (`seeded_from <= lender.records`: equal to `base_lent = scratch + base_conveyor`
/// on widened unified-memory conveyors so the bulk extension `[base_lent, wide_lent)`
/// lives in the seed-addressable `Records` backing without duplicating memory),
/// and where each form's view lies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScratchPlan {
    pub lender: Lender,
    pub seeded_from: u64,
    pub layout: ScratchLayout,
}

/// The lender's records `bytes` of each of its record tensors reach: the
/// most of any tensor, each counted in its own records.
fn lent_records(record: RecordTensors<RecordTensor>, bytes: &RecordTensors<u64>) -> Result<u64, String> {
    record.iter().try_fold(0u64, |most, (kind, tensor)| {
        let record = tensor.record_bytes()?;
        Ok(most.max(bytes.get(kind).map_or(0, |&bytes| bytes.div_ceil(record))))
    })
}

/// What carries the conveyor, and the conveyor the scratch rounds' converts
/// read (`V` its records).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConveyorPlan {
    pub carrier: ConveyorCarrier,
    pub conveyor: ConveyorLayout,
}

/// What a bank lends a prompt group, derived once from its structure as its
/// plan is made ([`BankStructure::lending`]): where its conveyor lies
/// ([`ExpertBankPlan::conveyor`]) and where its scratch does
/// ([`ExpertBankPlan::scratch`]). A bank whose conveyor or scratch has no
/// layout has no plan, so every sizing and binding past planning reads them
/// here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Lending {
    conveyor: ConveyorPlan,
    scratch: ScratchPlan,
}

/// A bank's structure with what derives from it: made only by
/// [`Self::new`], which derives its lending and its pools' granules, and
/// never changed after, so its conveyor, scratch and granules are always
/// its structure's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Structured {
    backend: seismic::BackendName,
    graph_cost: seismic::GraphCost,
    selected: u64,
    host: HostTier,
    groups: Vec<BankGroup>,
    layers: BankLayers,
    /// `W`: scratch window slots (`round_records <= W <= widest`).
    window_slots: u64,
    /// Widest decode step (`1..=VERIFY_ROWS`) this bank sizes decode reserves for.
    decode_rows: u64,
    lending: Lending,
    /// Deduplicated distinct record-slab granules across groups (1 for uniform
    /// models), in order of first appearance.
    granules: Vec<u64>,
    /// Index into `granules` for each bank group.
    group_pool: Vec<usize>,
    /// Index into `granules` of the largest granule, which banked stored tables
    /// (`BankTable`) claim from.
    table_pool: usize,
}

impl Structured {
    /// The structure of `groups` over `layers`, `selected` experts a row,
    /// on `backend` with `graph_cost` beside `host`, with its scratch bounded
    /// to `window_slots` (defaulting to `widest`), its lending
    /// ([`BankStructure::lending`]) and each group's record slab granule
    /// ([`ExpertBankPlan::granules`]); or why its lending or a granule cannot
    /// be made.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        backend: seismic::BackendName,
        graph_cost: seismic::GraphCost,
        selected: u64,
        host: HostTier,
        groups: Vec<BankGroup>,
        layers: BankLayers,
        window_slots: Option<u64>,
        decode_rows: u64,
    ) -> Result<Self, String> {
        let widest = layers.widest().get();
        let window_slots = window_slots.unwrap_or(widest);
        let decode_rows = decode_rows.clamp(1, magnitude_kernels::constants::VERIFY_ROWS);
        let structure = BankStructure { graph_cost, groups: &groups, layers: &layers, selected, host, window_slots, decode_rows };
        let round = structure.round_records();
        if window_slots < round || window_slots > widest {
            return Err(format!("scratch window slots {window_slots} must lie in {round}..={widest}"));
        }
        let lending = structure.lending()?;
        let mut granules = Vec::new();
        let mut group_pool = Vec::with_capacity(groups.len());
        for group in &groups {
            let granule = record_slab(&group.record)?.granule()?;
            let pool = match granules.iter().position(|&known| known == granule) {
                Some(index) => index,
                None => {
                    granules.push(granule);
                    granules.len() - 1
                }
            };
            group_pool.push(pool);
        }
        let table_pool = granules
            .iter()
            .enumerate()
            .max_by_key(|&(_, &g)| g)
            .expect("a bank holds a group")
            .0;
        Ok(Self { backend, graph_cost, selected, host, groups, layers, window_slots, decode_rows, lending, granules, group_pool, table_pool })
    }

    pub(super) fn backend(&self) -> seismic::BackendName {
        self.backend
    }

    pub(super) fn graph_cost(&self) -> seismic::GraphCost {
        self.graph_cost
    }

    /// [`ExpertBankPlan::granules`].
    pub(super) fn granules(&self) -> &[u64] {
        &self.granules
    }

    /// [`ExpertBankPlan::group_pools`].
    pub(super) fn group_pools(&self) -> &[usize] {
        &self.group_pool
    }

    /// [`ExpertBankPlan::table_pool`].
    pub(super) fn table_pool(&self) -> usize {
        self.table_pool
    }

    /// [`ExpertBankPlan::table_granule`].
    pub(super) fn table_granule(&self) -> u64 {
        self.granules[self.table_pool]
    }

    /// [`ExpertBankPlan::window_slots`].
    pub(super) fn window_slots(&self) -> u64 {
        self.window_slots
    }

    pub(super) fn groups(&self) -> &[BankGroup] {
        &self.groups
    }

    pub(super) fn layers(&self) -> &BankLayers {
        &self.layers
    }

    /// Its parts, which [`Self::new`] makes a structure of again.
    #[cfg(test)]
    pub(super) fn into_parts(self) -> (u64, HostTier, Vec<BankGroup>, BankLayers) {
        (self.selected, self.host, self.groups, self.layers)
    }
}

/// The part of a bank's plan its lending derives from: its groups and
/// layers, the experts a row selects, its host tier, and its scratch window
/// slots (`W`), none of which changes once the plan is made.
#[derive(Clone, Copy)]
pub(super) struct BankStructure<'a> {
    pub(super) graph_cost: seismic::GraphCost,
    pub(super) groups: &'a [BankGroup],
    pub(super) layers: &'a BankLayers,
    pub(super) selected: u64,
    pub(super) host: HostTier,
    pub(super) window_slots: u64,
    pub(super) decode_rows: u64,
}

impl ExpertBankPlan {
    /// The structure its lending derives from ([`BankStructure`]).
    pub(super) fn structure(&self) -> BankStructure<'_> {
        let structured = &self.structured;
        BankStructure {
            graph_cost: structured.graph_cost,
            groups: &structured.groups,
            layers: &structured.layers,
            selected: structured.selected,
            host: structured.host,
            window_slots: structured.window_slots,
            decode_rows: structured.decode_rows,
        }
    }

    /// `K`: the experts a row selects.
    pub fn selected(&self) -> u64 {
        self.structured.selected
    }

    /// The widest decode step (rows) this bank sizes its decode reserves for.
    pub fn decode_rows(&self) -> u64 {
        self.structured.decode_rows
    }

    /// The deduplicated distinct record-slab granules across the bank's groups
    /// (1 for uniform models), in order of first appearance: each group claims
    /// records from the pool of its own granule ([`Self::group_pool`],
    /// [`Self::group_granule`]), so smaller groups are never charged a larger
    /// group's slab size.
    pub fn granules(&self) -> &[u64] {
        self.structured.granules()
    }

    /// The index into [`Self::granules`] (and [`Self::blocks`]) for bank group `group`.
    pub fn group_pool(&self, group: usize) -> usize {
        self.structured.group_pools()[group]
    }

    /// Each bank group's index into [`Self::granules`].
    pub fn group_pools(&self) -> &[usize] {
        self.structured.group_pools()
    }

    /// The bytes of a granule of group `group`'s records pool.
    pub fn group_granule(&self, group: usize) -> u64 {
        self.structured.granules()[self.group_pool(group)]
    }

    /// The index into [`Self::granules`] of the pool holding banked stored
    /// tables (`BankTable`): the largest granule pool.
    pub fn table_pool(&self) -> usize {
        self.structured.table_pool()
    }

    /// The granule bytes of the pool holding banked stored tables (`BankTable`).
    pub fn table_granule(&self) -> u64 {
        self.structured.table_granule()
    }

    /// What its device gives it ([`BankSubstrate`]).
    pub fn substrate(&self) -> super::BankSubstrate {
        super::BankSubstrate {
            backend: self.structured.backend,
            allocations: self.allocations,
            host: self.structured.host,
            has_side_queue: self.has_side_queue,
            wddm: self.wddm,
            site_workers: self.site_workers,
            mapped_bank: self.mapped_bank,
            graph_cost: self.structured.graph_cost,
        }
    }

    /// How the host tier is held on the device (`platform::host_tier`): a
    /// bank streams only beside one, so a device without one holds its
    /// experts resident or is refused (`UnstreamedExperts::Untiered`), and
    /// every bank has a store its conveyor lies in. The tier is every miss's
    /// first store, in the bank's own form: each group's record tensors again,
    /// resident as the device holds them, in the tier's own granule pool for
    /// every expert of the group's layers ([`Self::host_extent`]) and committed
    /// by host slots ([`Self::host_records`]), so the host lands file misses
    /// into it and the device reads it in place; where it lies across a link
    /// the host promotes from it by a pure copy on the copy engine
    /// (`watcher::link`), surrendering non-lent copies so the tiers hold
    /// disjoint sets (`VRAM ⊥ HostTier`) and writing evicted experts back when
    /// that pays (`Directory::exit`).
    pub fn host(&self) -> HostTier {
        self.structured.host
    }

    /// Its groups of layers of one record form.
    pub fn groups(&self) -> &[BankGroup] {
        &self.structured.groups
    }

    /// Every streamed routed layer, in decoder order.
    pub fn layers(&self) -> &BankLayers {
        &self.structured.layers
    }

    /// The conveyor's active record count (`V` of `routed_round`): starts at
    /// the demand-only baseline [`BankStructure::conveyor_records`] and may be
    /// widened post-settlement capacity-neutrally via
    /// [`Self::with_capacity_neutral_conveyor`].
    pub fn conveyor_records(&self) -> u64 {
        self.structured.lending.conveyor.conveyor.records
    }

    /// Rebuild this bank's lending layout with `records` conveyor records
    /// (`base_conveyor <= records <= window_slots`), keeping all other bank
    /// structure, slots, and paths unchanged.
    pub(crate) fn with_conveyor_records(&self, records: u64) -> Result<Self, String> {
        let structure = self.structure();
        let base = structure.conveyor_records();
        if records < base || records > structure.window_slots {
            return Err(format!(
                "conveyor records {records} must lie in {base}..={}",
                structure.window_slots
            ));
        }
        self.conveying(records)
    }

    pub(crate) fn with_covered_conveyor(&self) -> Result<Self, String> {
        self.conveying(self.round_records().min(self.window_slots()))
    }

    fn conveying(&self, records: u64) -> Result<Self, String> {
        let lending = self.structure().lending_with_conveyor(records)?;
        let mut next = self.clone();
        next.structured.lending = lending;
        Ok(next)
    }

    /// Binary-search the widest `records` in `base..=max_records` whose
    /// [`Self::with_conveyor_records`] candidate satisfies `admits`.
    fn search_widened_conveyor(
        &self,
        base: u64,
        max_records: u64,
        admits: impl Fn(&Self) -> bool,
    ) -> Self {
        let mut lo = base;
        let mut hi = max_records;
        let mut best: Option<Self> = None;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            match self.with_conveyor_records(mid) {
                Ok(cand) if admits(&cand) => {
                    lo = mid;
                    best = Some(cand);
                }
                _ => {
                    hi = mid - 1;
                }
            }
        }
        best.unwrap_or_else(|| self.clone())
    }

    /// Non-circular, capacity-neutral conveyor widening: given a bank whose
    /// `slots` and `paths` have already been settled on the demand-only
    /// baseline (`2 * round_records`), widen the conveyor strictly without
    /// increasing VRAM charge or changing any group's resident bank slots:
    ///
    /// - On unified memory (`HostTier::Unified`), the conveyor shares the
    ///   lender group's single store (`ConveyorCarrier::Bank`), so widening
    ///   stays strictly within the lender's already-committed spare resident
    ///   envelope above `decode_records(lender)` with zero extra charged bytes
    ///   and keeps `seeded_from` at baseline `lent`.
    /// - On discrete devices (`HostTier::Linked`), the conveyor lives in host
    ///   RAM (`ConveyorCarrier::HostTier`), leaving VRAM `lent`,
    ///   `records_at`, `resident_charge`, and `needed_slots` unchanged (zero
    ///   extra VRAM cost). Widening is bounded by `window_slots`, per-layer
    ///   cold experts (`cold_cap`), the storage plane's maximum streaming
    ///   window (`4 * FULL_DEPTH * FULL_READ`), optional `host_slack_bytes`
    ///   (so widening never displaces settled `HostTier` slots or exceeds host
    ///   RAM), and optional `max_allocation_bytes` (so `largest_lent` never
    ///   exceeds the device's single-allocation limit).
    ///
    /// When the bank is whole-resident or no spare envelope exists, returns
    /// `self.clone()` unchanged (clean no-slack fallback).
    pub fn with_capacity_neutral_conveyor(
        &self,
        host_slack_bytes: Option<u64>,
        max_allocation_bytes: Option<u64>,
    ) -> Self {
        let base = self.conveyor_records();
        let window_slots = self.window_slots();
        if base >= window_slots || self.whole() {
            return self.clone();
        }
        let slots = self.slots;
        let lender = self.lender_group();
        let committed_lender = self.records_at(lender, slots);
        let lender_layers = self.groups()[lender].layers.len() as u64;
        let base_committed: Vec<u64> = (0..self.groups().len())
            .map(|g| self.records_at(g, slots))
            .collect();
        let alloc_ok = |cand: &Self| -> bool {
            max_allocation_bytes
                .is_none_or(|limit| matches!(cand.largest_lent(), Ok(bytes) if bytes <= limit))
        };
        match self.host() {
            HostTier::Unified(_) => {
                // Protect the lender group's full decode working-set & seed-destination
                // entitlement (`decode_records(lender) = request_records(lender) + group_tier_reserve`)
                // above `lent` (`Directory::seeded_from(lender) == lent`), so widening
                // the UMA conveyor never starves `pe128` prompt-end seeding of lender-group
                // layers at decode token 1.
                let max_lent = committed_lender.saturating_sub(self.decode_records(lender));
                // Never widen the UMA conveyor beyond the expected cold-expert count
                // per layer (`E - V`), so high-residency UMA hosts (e.g. V=300/384)
                // never over-lease lender bank records and evict hot decode residents.
                let resident_per_layer = committed_lender
                    .saturating_sub(self.group_tier_reserve())
                    / lender_layers.max(1);
                let cold_cap = self.widest().get().saturating_sub(resident_per_layer);
                let max_records = window_slots.min(cold_cap).max(base);
                if base >= max_records {
                    return self.clone();
                }
                let total_charge = |plan: &Self| -> Option<u64> {
                    let pooled = plan.resident_charge(slots).ok()?;
                    let lent_bytes = plan.lent(lender).checked_mul(plan.group_granule(lender))?;
                    pooled.checked_add(lent_bytes)
                };
                let Some(base_charge) = total_charge(self) else {
                    return self.clone();
                };
                self.search_widened_conveyor(base, max_records, |cand| {
                    if cand.scratch().lender.records > max_lent
                        || cand.needed_slots() > slots
                        || !alloc_ok(cand)
                    {
                        return false;
                    }
                    if !(0..self.groups().len()).all(|g| cand.records_at(g, slots) == base_committed[g]) {
                        return false;
                    }
                    total_charge(cand).is_some_and(|charge| charge <= base_charge)
                })
            }
            HostTier::Linked => {
                let held_lender: u64 = self
                    .member_layers(lender)
                    .map(|layer| self.layer_vram_slots(layer, slots))
                    .sum();
                let resident_per_layer = held_lender / lender_layers.max(1);
                let cold_cap = self.widest().get().saturating_sub(resident_per_layer);
                // Cap pinned host-shared conveyor memory to the storage plane's
                // maximum streaming window (`4 * FULL_DEPTH * FULL_READ = 256 MiB`)
                // so discrete Plain loads saturate NVMe read-ahead + conversion
                // without pinning multi-GiB host allocations on huge-expert models.
                let granule = self.group_granule(lender).max(1);
                let streaming_window_bytes =
                    4 * seismic_io::disk::FULL_DEPTH * seismic_io::disk::FULL_READ;
                let pipeline_cap = streaming_window_bytes.div_ceil(granule);
                let max_records = window_slots.min(cold_cap).min(pipeline_cap).max(base);
                if base >= max_records {
                    return self.clone();
                }
                let base_vram_lent = self.lent(lender);
                let base_seeded_from = self.seeded_from(lender);
                let base_host_lent = self.host_lent(lender);
                let Ok(base_resident_charge) = self.resident_charge(slots) else {
                    return self.clone();
                };
                self.search_widened_conveyor(base, max_records, |cand| {
                    if cand.lent(lender) != base_vram_lent
                        || cand.seeded_from(lender) != base_seeded_from
                        || cand.needed_slots() > slots
                        || !alloc_ok(cand)
                    {
                        return false;
                    }
                    if !(0..self.groups().len()).all(|g| cand.records_at(g, slots) == base_committed[g]) {
                        return false;
                    }
                    if cand.resident_charge(slots).ok() != Some(base_resident_charge) {
                        return false;
                    }
                    if let Some(slack) = host_slack_bytes {
                        let extra_host_records = cand.host_lent(lender).saturating_sub(base_host_lent);
                        let Some(extra_host_bytes) = extra_host_records.checked_mul(granule) else {
                            return false;
                        };
                        if extra_host_bytes > slack {
                            return false;
                        }
                    }
                    true
                })
            }
        }
    }

    /// Where the conveyor lies (`ConveyorPlan`): read for a prompt group's
    /// layer as its steps' requests there are published, into records the
    /// host addresses, which the rounds' converts read in place (over the
    /// link on a discrete device). It works only while a prompt group runs,
    /// which holds its records for its life and returns them empty. Its
    /// records are the bottom records of the group of the most experts
    /// (the lender) in the store the host reads files into: on unified
    /// memory the bank's own (the one store, [`ConveyorCarrier::Bank`]);
    /// beside a discrete device the host tier's
    /// ([`ConveyorCarrier::HostTier`]), as the device's own memory is no
    /// memory the host reads into. The records lent are every one the lent
    /// layout ([`BankStructure::conveyor_layout`]) reaches, contiguous
    /// storage of their own (`BankAllocation::Lent`). On the one store
    /// the lender lends the conveyor and the scratch together, from its
    /// bottom records ([`Self::scratch`]), so its lent records are both's.
    pub fn conveyor(&self) -> &ConveyorPlan {
        &self.structured.lending.conveyor
    }

    /// Where the scratch lies ([`BankStructure::scratch`]).
    pub fn scratch(&self) -> &ScratchPlan {
        &self.structured.lending.scratch
    }

    /// The group whose records carry the conveyor and the scratch
    /// ([`BankStructure::lender_group`]).
    pub(super) fn lender_group(&self) -> usize {
        self.structured.lending.scratch.lender.group
    }

    /// The first record of group `group` a prompt group's seeds take, and
    /// so the first its seed copy and commit bind: the scratch (and baseline
    /// conveyor on the one store) lies in `[0, seeded_from)`, which the group
    /// holds claimed while it seeds, so the lender's seeds lie past them and
    /// its seed copy writes a view of its records disjoint from the scratch it
    /// reads; any bulk-prefill conveyor extension `[seeded_from, lent)` lives
    /// in the same seed-addressable `Records` backing and is released before
    /// seeding; every other group's from its first.
    pub fn seeded_from(&self, group: usize) -> u64 {
        Some(self.scratch())
            .filter(|scratch| scratch.lender.group == group)
            .map_or(0, |scratch| scratch.seeded_from)
    }

    /// Each layer's scratch form of each routed tensor
    /// ([`Self::scratch`]).
    pub fn layer_scratch_forms(&self) -> Vec<RecordTensors<usize>> {
        self.structure().layer_forms(|kind, tensor| ScratchForm { kind, resident: tensor.resident, matrix: tensor.matrix }).1
    }

    /// [`BankStructure::staging_pools`].
    pub fn staging_pools(&self) -> (Vec<StagingPool>, Vec<RecordTensors<usize>>) {
        self.structure().staging_pools()
    }
}

impl BankStructure<'_> {
    /// The most experts of any streamed layer ([`ExpertBankPlan::widest`]).
    pub(super) fn widest(self) -> u64 {
        self.layers.widest().get()
    }

    /// Bytes of one expert record in the lender group (sum of resident record
    /// bytes across the group's routed tensors, floored at `1`).
    fn lender_record_bytes(self) -> u64 {
        self.groups[self.lender_group()]
            .record
            .into_iter()
            .filter_map(|tensor| tensor.record_bytes().ok())
            .fold(0u64, u64::saturating_add)
            .max(1)
    }

    /// [`ExpertBankPlan::round_records`].
    ///
    /// On backends with chunked recorded-graph argument storage
    /// (`seismic::GraphCost::Chunked { chunk, .. }` with `chunk > 0`), each
    /// convert round adds `2 * chunk` bytes per streamed routed layer across
    /// `L` layers (`windows * window_rounds ≈ widest / R` total rounds per
    /// layer), while `round_records = R` adds `(1 + is_unified) * R * record_bytes`
    /// to the minimum scratch window and conveyor buffer floor. Minimizing
    /// `f(R) = 2 * L * chunk * (widest / R) + (1 + is_unified) * R * record_bytes`
    /// gives the closed-form optimum:
    /// `R* = ceil(sqrt(2 * L * chunk * widest / ((1 + is_unified) * record_bytes)))`,
    /// completely independent of `decode_rows` (preserving `plain_floor <=
    /// drafted_floor` monotonicity while keeping `W_min` small on wide-expert
    /// models with large `record_bytes`).
    ///
    /// On non-chunked backends (`GraphCost::None`, `GraphCost::Pooled`), keeps
    /// `decode_set(selected, widest, decode_rows).div_ceil(2)`.
    ///
    /// Both paths clamp to `[widest.div_ceil(u8::MAX), widest]` and `>= 1`,
    /// guaranteeing `window_rounds <= u8::MAX` so `BankPart::RoundList` u8
    /// indexing can never overflow.
    pub(super) fn round_records(self) -> u64 {
        let widest = self.widest();
        let u8_floor = widest.div_ceil(u64::from(u8::MAX)).max(1);
        match self.graph_cost {
            seismic::GraphCost::Chunked { chunk, .. } if chunk > 0 => {
                let layers = u128::from(self.layers.len() as u64);
                let is_unified = u128::from(matches!(self.host, HostTier::Unified(_)));
                let record_bytes = u128::from(self.lender_record_bytes());
                let numerator = 2u128
                    .saturating_mul(layers)
                    .saturating_mul(u128::from(chunk))
                    .saturating_mul(u128::from(widest));
                let denominator = (1 + is_unified).saturating_mul(record_bytes).max(1);
                let ratio = numerator.div_ceil(denominator);
                let root = ratio.isqrt();
                let optimal = if root * root < ratio { root + 1 } else { root };
                u64::try_from(optimal).unwrap_or(widest).clamp(u8_floor, widest)
            }
            _ => decode_set(self.selected, widest, self.decode_rows)
                .div_ceil(2)
                .clamp(u8_floor, widest),
        }
    }

    /// [`ExpertBankPlan::form`].
    pub(super) fn form(self) -> RecordForm {
        self.groups[0].record.form()
    }

    /// The group whose records carry the conveyor (`Lender`): the one of the
    /// most experts, the first of those.
    fn lender_group(self) -> usize {
        (0..self.groups.len())
            .max_by_key(|&group| {
                let experts = self.groups[group].layers.iter().map(|&layer| self.layers[layer].experts).sum::<u64>();
                (experts, std::cmp::Reverse(group))
            })
            .expect("a bank holds a group")
    }

    /// Demand-only baseline records of each stored form's conveyor (`V` of
    /// `routed_round`, [`ExpertBankPlan::conveyor`]): two rounds' records,
    /// bounded by `window_slots`, uniformly across unified memory and discrete
    /// hosts during settlement. Settled banks widen post-settlement
    /// capacity-neutrally via [`ExpertBankPlan::with_capacity_neutral_conveyor`].
    pub(super) fn conveyor_records(self) -> u64 {
        (2 * self.round_records()).min(self.window_slots)
    }

    /// The bank's lending ([`Lending`]) at the demand-only baseline conveyor
    /// depth, or why its conveyor or its scratch has no layout.
    pub(super) fn lending(self) -> Result<Lending, String> {
        self.lending_with_conveyor(self.conveyor_records())
    }

    /// The bank's lending ([`Lending`]) with `records` conveyor records.
    ///
    /// On unified memory (`HostTier::Unified`), `scratch` sits at offset 0 and
    /// `conveyor` follows `scratch`, so:
    /// - `[0, scratch_lent)`: scratch (always lent during a prompt group),
    /// - `[scratch_lent, base_lent)`: baseline conveyor (`0..base_conveyor`,
    ///   always lent during a prompt group),
    /// - `[base_lent, wide_lent)`: bulk-prefill conveyor extension
    ///   (`base_conveyor..records`), physically backed once in `Records` and
    ///   released to `Directory::seed` before `sequence == last` seeding.
    pub(super) fn lending_with_conveyor(self, records: u64) -> Result<Lending, String> {
        let group = self.lender_group();
        let pools = self.staging_pools().0;
        let scratch_layout = self.scratch_layout()?;
        match self.host {
            HostTier::Unified(_) => {
                let conveyor = self.conveyor_layout_from(&pools, records, &scratch_layout.bytes)?;
                let wide_records = lent_records(self.groups[group].record, &conveyor.bytes)?;
                let base_conveyor = self.conveyor_records().min(records);
                let base_layout = self.conveyor_layout_from(&pools, base_conveyor, &scratch_layout.bytes)?;
                let base_lent = lent_records(self.groups[group].record, &base_layout.bytes)?;
                let lender = Lender { group, records: wide_records };
                let scratch = ScratchPlan {
                    lender,
                    seeded_from: base_lent,
                    layout: scratch_layout,
                };
                Ok(Lending {
                    conveyor: ConveyorPlan {
                        carrier: ConveyorCarrier::Bank(lender),
                        conveyor,
                    },
                    scratch,
                })
            }
            HostTier::Linked => {
                let zero = self.form().each(|_| Ok::<_, String>(0))?;
                let conveyor = self.conveyor_layout_from(&pools, records, &zero)?;
                let scratch_records = lent_records(self.groups[group].record, &scratch_layout.bytes)?;
                let scratch = ScratchPlan {
                    lender: Lender { group, records: scratch_records },
                    seeded_from: scratch_records,
                    layout: scratch_layout,
                };
                let host_records = lent_records(self.groups[group].record, &conveyor.bytes)?;
                Ok(Lending {
                    conveyor: ConveyorPlan {
                        carrier: ConveyorCarrier::HostTier(Lender { group, records: host_records }),
                        conveyor,
                    },
                    scratch,
                })
            }
        }
    }

    /// The conveyor's layout in the lender's lent records of the store the
    /// host reads files into ([`ExpertBankPlan::conveyor`]).
    pub(super) fn conveyor_alone(self) -> Result<ConveyorLayout, String> {
        self.conveyor_layout(&self.staging_pools().0, self.conveyor_records())
    }

    /// Where the scratch lies (`ScratchLayout`) from byte offset 0 of the
    /// lender's lent bank records: one widest layer of every routed tensor's
    /// every resident form, which a prompt group's rounds convert each layer's
    /// cold experts into (slot `e` holding expert `e`) and its pass reads them
    /// from, each layer through the view of its own form.
    fn scratch_layout(self) -> Result<ScratchLayout, String> {
        let (forms, experts) = self.scratch_forms();
        let mut offsets = vec![0u64; forms.len()];
        // A prompt group converts one layer at a time, so every form of a
        // tensor shares the same bytes: each view lies from the tensor's
        // start, and the region reaches the farthest.
        let bytes = self.form().each(|kind| {
            let mut bytes = 0u64;
            for (index, form) in forms.iter().enumerate().filter(|(_, form)| form.kind == kind) {
                let rows = experts[index];
                let (_, alignment) = seismic::Tensor::canonical_layout(form.resident, &[rows, form.matrix[0], form.matrix[1]])
                    .map_err(|error| format!("{} scratch: {error}", form.resident.name()))?;
                let offset = 0u64.next_multiple_of(alignment.max(1));
                offsets[index] = offset;
                let end = record_bytes(form.resident, form.matrix)?
                    .checked_mul(rows)
                    .and_then(|view| view.checked_add(offset))
                    .ok_or_else(|| format!("{} scratch bytes overflow", form.resident.name()))?;
                bytes = bytes.max(end);
            }
            Ok::<_, String>(bytes)
        })?;
        Ok(ScratchLayout { experts, offsets, bytes })
    }

    /// The scratch's forms ([`ScratchForm`]), each with the most experts of
    /// the layers of that form bounded by `window_slots`, its view's slots.
    pub(super) fn scratch_forms(self) -> (Vec<ScratchForm>, Vec<u64>) {
        let (forms, layers) = self.layer_forms(|kind, tensor| ScratchForm { kind, resident: tensor.resident, matrix: tensor.matrix });
        let mut experts = vec![0u64; forms.len()];
        for (layer, of) in self.layers.iter().zip(&layers) {
            for (_, &form) in of.iter() {
                experts[form] = experts[form].max(layer.experts.min(self.window_slots));
            }
        }
        (forms, experts)
    }

    /// Where each staging pool's conveyor of `records` records lies from byte
    /// offset 0 of its tensor's carrier (`RecordForm::carrier`).
    pub(super) fn conveyor_layout(self, pools: &[StagingPool], records: u64) -> Result<ConveyorLayout, String> {
        let zero = self.form().each(|_| Ok::<_, String>(0))?;
        self.conveyor_layout_from(pools, records, &zero)
    }

    /// Where each staging pool's conveyor of `records` records lies starting
    /// at `start` bytes into the lender's lent records of its tensor's carrier
    /// (`RecordForm::carrier`), all pools carried by the same tensor sharing
    /// one aligned region.
    fn conveyor_layout_from(
        self,
        pools: &[StagingPool],
        records: u64,
        start: &RecordTensors<u64>,
    ) -> Result<ConveyorLayout, String> {
        let mut offsets = vec![0u64; pools.len()];
        let form = self.form();
        let bytes = form.each(|kind| {
            let from = *start.get(kind).expect("each tensor of the form");
            let mut bytes = from;
            for (index, pool) in pools.iter().enumerate().filter(|(_, pool)| form.carrier(pool.kind) == kind) {
                let (_, alignment) =
                    seismic::Tensor::canonical_layout(pool.source, &[records, pool.matrix[0], pool.matrix[1]])
                        .map_err(|error| format!("{} conveyor: {error}", pool.source.name()))?;
                let offset = from.next_multiple_of(alignment.max(1));
                offsets[index] = offset;
                let end = pool
                    .record_bytes()?
                    .checked_mul(records)
                    .and_then(|conveyor| conveyor.checked_add(offset))
                    .ok_or_else(|| format!("{} conveyor bytes overflow", pool.source.name()))?;
                bytes = bytes.max(end);
            }
            Ok::<_, String>(bytes)
        })?;
        Ok(ConveyorLayout { records, offsets, bytes })
    }

    /// The staging pools, and each layer's pool of each routed tensor: one
    /// per stored form, each with its conveyor.
    pub(super) fn staging_pools(self) -> (Vec<StagingPool>, Vec<RecordTensors<usize>>) {
        self.layer_forms(StagingPool::of)
    }

    /// The distinct forms `form` makes of each layer's record of each
    /// routed tensor, in order of first use, and each layer's index of its
    /// own of each.
    fn layer_forms<F: PartialEq>(
        self,
        form: impl Fn(RoutedTensor, RecordTensor) -> F,
    ) -> (Vec<F>, Vec<RecordTensors<usize>>) {
        let mut forms: Vec<F> = Vec::new();
        let layers = self
            .layers
            .iter()
            .map(|layer| {
                self.groups[layer.group].record.map(|kind, tensor| {
                    let each = form(kind, tensor);
                    match forms.iter().position(|known| *known == each) {
                        Some(index) => index,
                        None => {
                            forms.push(each);
                            forms.len() - 1
                        }
                    }
                })
            })
            .collect();
        (forms, layers)
    }
}
