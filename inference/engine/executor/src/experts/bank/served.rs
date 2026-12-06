use super::{ExpertBank, HeldTable};
use magnitude_cost_model::LiveDecode;
use crate::planning::BankTier;
use crate::domain::{BankHolding, BankResize, BankResized, BankStep, DomainError, ElasticBank, ExpertResidency, ResizeTimes, TableResidency};
use crate::experts::derived::{BankShape, HoldingTarget};
use crate::memory::ledger::{CacheReclaimer, Claim, CommittedKind, DeviceLedgers, ReclaimError, Recorded};
use crate::CompletionWake;
use std::time::{Duration, Instant};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Whether a banked stored table is small enough (`< 2%` of the bank's live
/// resident capacity) that shrinking it while bank slots remain above floor
/// trades negligible memory for `MTLSharedEvent` / miss-service cuts on every
/// decode step. Single owner shared by [`TableReclaimer`] and [`ServedBank`].
fn keep_table_resident(bank: &ExpertBank, ceiling: u64) -> Result<bool, String> {
    let slots = bank.slots();
    if slots <= bank.floor(BankTier::Bank) {
        return Ok(false);
    }
    let table_charge = crate::planning::BankTable::charge(bank.plan.table_block(), bank.plan.table_granule(), ceiling)?;
    let bank_charge = bank.counts.resident_charge(slots);
    Ok(table_charge.saturating_mul(50) < bank_charge)
}

/// Synchronous [`CacheReclaimer`] for one auxiliary stored table
/// (`BankHolding::Table`), holding only weak references so it never extends
/// the bank's or table's lifetime. Reclaimed before `CacheKind::Bank` via the
/// single ordered `CacheKind` priority (`Spare < GraphSlots < Table < Bank`).
struct TableReclaimer {
    bank: Weak<ExpertBank>,
    table: Weak<crate::stored_table::StoredTable>,
    index: usize,
    floor: u64,
    ceiling: u64,
}

impl CacheReclaimer for TableReclaimer {
    fn reclaim(&self, need: u64) -> Result<u64, ReclaimError> {
        if need == 0 {
            return Ok(0);
        }
        let (Some(bank), Some(table)) = (self.bank.upgrade(), self.table.upgrade()) else {
            return Err(ReclaimError::AtFloor);
        };
        if keep_table_resident(&bank, self.ceiling).map_err(ReclaimError::Invariant)? {
            return Err(ReclaimError::AtFloor);
        }
        // Wait for a gap between flights before mutating a stored table's slabs.
        if !bank.watcher.shared().in_gap() {
            return Err(ReclaimError::AtFloor);
        }
        let from = table.records();
        if from <= self.floor {
            return Err(ReclaimError::AtFloor);
        }
        let (block, granule) = (bank.plan.table_block(), bank.plan.table_granule());
        let charge = |records: u64| crate::planning::BankTable::charge(block, granule, records).map_err(ReclaimError::Invariant);
        let Some(to) = crate::planning::releasing(from, self.floor, need, charge)? else {
            return Err(ReclaimError::AtFloor);
        };
        let holding = BankHolding::Table { table: self.index };
        let tier = bank
            .plan
            .holding_storage(holding)
            .ok_or_else(|| ReclaimError::Invariant(format!("{holding:?} of a bank without it")))?;
        let before = table.charged_bytes();
        let floor_charge = charge(self.floor)?;
        let returned = bank
            .cache
            .changes()
            .clone()
            .back(|_| {
                match table.resize(to).map_err(|error| ReclaimError::Invariant(error.to_string()))? {
                    Ok(()) => {}
                    Err(refusal) => return Err(ReclaimError::Invariant(format!("stored table refused shrink: {refusal}"))),
                }
                let after = table.charged_bytes();
                let released = before.saturating_sub(after);
                let above = charge(table.records())?.saturating_sub(floor_charge);
                bank.cache.fit(holding, above);
                let returned = bank
                    .return_freed_sync(tier, released.max(need))
                    .map_err(|error| ReclaimError::Invariant(error.to_string()))?;
                Ok(returned)
            })?;
        match returned {
            0 => Err(ReclaimError::AtFloor),
            n => Ok(n),
        }
    }
}

/// A load's expert bank as the domain resizes it (`ElasticBank`): the bank
/// and the stored tables it holds (`ExpertBankPlan::tables`), the one owner
/// of the memory of all of them.
pub(crate) struct ServedBank {
    bank: Arc<ExpertBank>,
    tables: Vec<HeldTable>,
    /// The resizes of tables done when asked, each until an advance
    /// reports it, in the order they were done.
    finished: Mutex<std::collections::VecDeque<BankResized>>,
    /// Its committed claims, held for the load: a linked tier's landing
    /// rows and each holding's floor.
    _floors: Vec<Claim>,
    /// Whether post-startup host-tier backing ([`Self::begin_host_backing`])
    /// has already been started; makes `begin_host_backing` idempotent.
    host_backing_started: AtomicBool,
}

impl ServedBank {
    /// The bank as the load serves it, its memory carved from what the
    /// load recorded allocating as it started (`recorded`, of `ledgers`):
    /// the target import allocated the bank whole, so a linked tier's
    /// landing rows (`ExpertBankPlan::landing`) and each holding's floor
    /// are committed of it, and what each holds above its floor is cache of
    /// it, never admitted again. A host tier backing to its load-time slots
    /// from the bank's open (`ExpertBank::back_host`) holds its import's
    /// claim to them as a growth from then (`ExpertBank::open`): allocated
    /// as its slots back it, cache of what it backed once it ends.
    pub fn new(
        bank: Arc<ExpertBank>,
        tables: Vec<HeldTable>,
        ledgers: &DeviceLedgers,
        recorded: &mut Recorded,
    ) -> Result<Self, DomainError> {
        bank.cache.served_on(ledgers, if bank.cache.host_opened() { bank.plan.host_slots } else { 0 });
        for (index, held) in tables.iter().enumerate() {
            bank.cache.set_table_reclaimer(
                index,
                Arc::new(TableReclaimer {
                    bank: Arc::downgrade(&bank),
                    table: Arc::downgrade(&held.table),
                    index,
                    floor: held.plan.floor,
                    ceiling: held.plan.records.get(),
                }),
            );
        }
        let served = Self {
            bank,
            tables,
            finished: Mutex::default(),
            _floors: Vec::new(),
            host_backing_started: AtomicBool::new(false),
        };
        let mut floors = Vec::new();
        if let Some(need) = served.bank.plan.landing().map_err(DomainError::invariant)? {
            let ledger = ledgers.of(served.storage(BankHolding::Host)?);
            floors.push(recorded.carve(&ledger.store(), CommittedKind::Landing, ledger.bytes(&need)));
        }
        let landed = floors.iter().map(Claim::bytes).sum::<u64>();
        for target in served.targets()? {
            let floor = (target.charge)(target.shape.floor_slots());
            // A linked tier's floor holds its landing rows, carved above.
            let floor = match target.holding {
                BankHolding::Host => floor.saturating_sub(landed),
                _ => floor,
            };
            let store = ledgers.of(target.tier).store();
            floors.push(recorded.carve(&store, CommittedKind::BankFloor, floor));
            let from = (target.charge)(target.shape.floor_slots());
            let above = (target.charge)(target.at) - from;
            // A host tier's slots are allocated in its claim as each backs,
            // from the bank's open (`BankCache::opened`), until an advance
            // settles it.
            match target.holding {
                BankHolding::Host if served.bank.plan.host_slots > 0 => {}
                holding => {
                    let reclaim = served.bank.cache.reclaim_for(holding);
                    let kind = super::cache::BankCache::cache_kind(holding);
                    served.bank.cache.hold(holding, recorded.carve(&store, CommittedKind::Backing(crate::memory::ledger::PoolClass::Records), above).into_backed_cache(kind, reclaim));
                }
            }
        }

        Ok(Self { _floors: floors, ..served })
    }

    /// Whether this bank has a linked host tier with planned load-time host
    /// slots awaiting post-domain backing ([`Self::begin_host_backing`]).
    pub(crate) fn has_planned_host_tier(&self) -> bool {
        self.bank.plan.host_slots > 0 && self.bank.host_tier().is_some()
    }

    /// Most host slots in `[0, limit]` that fit within the host tier's current
    /// charged bytes plus `device_room` additional bytes on the device's
    /// host-tier heap.
    fn device_host_slots(&self, limit: u64, device_room: u64) -> u64 {
        let counts = &self.bank.counts;
        let above_floor = self
            .bank
            .host_charged()
            .saturating_add(device_room)
            .saturating_sub(counts.host_charge(0));
        let shape = BankShape::new(self.bank.plan.tier_block_bytes(BankTier::Host), 0, limit, limit);
        crate::experts::derived::target_slots(above_floor, &shape, &|s| counts.host_charge(s))
    }

    /// Start background backing of the linked host tier after domain
    /// allocation, clamped to what the fresh post-domain `HostRam` reading
    /// and any device-side host-tier heap budget (such as Vulkan's GTT heap)
    /// actually admit. Any slots trimmed below `plan.host_slots` are shed
    /// from `BankCache` immediately so no phantom `CacheKind::Bank` bytes
    /// remain in the ledger.
    pub(crate) fn begin_host_backing(&self, ledgers: &DeviceLedgers) -> Result<(), DomainError> {
        if !self.has_planned_host_tier() || self.host_backing_started.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let trimmed = seismic::return_freed_pages();
        if trimmed > 0 {
            tracing::info!("returned {trimmed} freed host bytes before host tier backing");
        }
        let host_estimate = ledgers.host().estimate();
        let planned = self.bank.plan.host_slots;
        let device_room = self.bank.device.host_tier_headroom();
        let mut clamped = crate::experts::derived::clamped_host_slots(&host_estimate, &self.bank.plan);
        if let Some(device_room) = device_room {
            clamped = clamped.min(self.device_host_slots(planned, device_room));
        }
        if self.bank.cache.host_opened() {
            self.bank.cache.fit(BankHolding::Host, self.above_floor(BankHolding::Host, clamped)?);
        } else if clamped > 0 {
            let ledger = ledgers.host();
            while clamped > 0 {
                let bytes = self.above_floor(BankHolding::Host, clamped)?;
                match ledger.change(|keeping| {
                    ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::Records, bytes)
                }) {
                    Ok(claim) => {
                        self.bank.cache.open_host(clamped, Some(claim));
                        break;
                    }
                    Err(_) => clamped -= 1,
                }
            }
        }
        if clamped < planned {
            tracing::info!(
                "host tier backing clamped from {planned} to {clamped} host slots after domain allocation \
                 (live pinned host import room {} bytes, device host-tier headroom {:?} bytes)",
                host_estimate.pinned_import_room(),
                device_room,
            );
        }
        if clamped > 0 {
            if let Err(error) = self.bank.back_host_to(clamped, ledgers.host().clone()) {
                self.bank.cache.fit(BankHolding::Host, 0);
                return Err(error);
            }
        }
        Ok(())
    }

    /// The pool `holding` lies in (`ExpertBankPlan::holding_storage`).
    fn storage(&self, holding: BankHolding) -> Result<BankTier, DomainError> {
        self.bank.plan.holding_storage(holding).ok_or_else(|| DomainError::invariant(format!("{holding:?} of a bank without it")))
    }

    /// `holding`'s size now: its slots, host slots or records.
    fn size(&self, holding: BankHolding) -> u64 {
        match holding {
            BankHolding::Experts => self.bank.slots(),
            BankHolding::Host => self.bank.host_slots(),
            BankHolding::Table { table } => self.tables[table].table.records(),
        }
    }

    /// What `holding` is charged holding `at` (slots, host slots or
    /// records), a granule of its pool a record.
    fn holding_charge(&self, holding: BankHolding, at: u64) -> Result<u64, DomainError> {
        let counts = &self.bank.counts;
        match holding {
            BankHolding::Experts => Ok(counts.resident_charge(at)),
            BankHolding::Host => Ok(counts.host_charge(at)),
            BankHolding::Table { .. } => crate::planning::BankTable::charge(self.bank.plan.table_block(), self.bank.plan.table_granule(), at).map_err(DomainError::invariant),
        }
    }

    /// The shallowest shrink of `holding` from `from` releasing `bytes`
    /// ([`crate::planning::releasing`]), down to its floor.
    fn releasing(&self, holding: BankHolding, from: u64, bytes: u64) -> Result<Option<u64>, DomainError> {
        crate::planning::releasing(from, self.floor(holding), bytes, |at| self.holding_charge(holding, at))
    }

    /// `holding`'s floor, in slots or records. Small stored tables (`< 2%` of
    /// live bank capacity while bank slots remain above floor) hold their full
    /// ceiling so they are never shrunk below 100% residency.
    fn floor(&self, holding: BankHolding) -> u64 {
        match holding {
            BankHolding::Experts => self.bank.floor(BankTier::Bank),
            BankHolding::Host => self.bank.floor(BankTier::Host),
            BankHolding::Table { table } => {
                let held = &self.tables[table];
                let ceiling = held.plan.records.get();
                if keep_table_resident(&self.bank, ceiling).unwrap_or(false) {
                    ceiling
                } else {
                    held.plan.floor
                }
            }
        }
    }

    /// The bytes `holding` holds above its floor at `at` slots or records:
    /// what its cache holds at most ([`super::cache::BankCache::fit`]).
    fn above_floor(&self, holding: BankHolding, at: u64) -> Result<u64, DomainError> {
        Ok(self.holding_charge(holding, at)?.saturating_sub(self.holding_charge(holding, self.floor(holding))?))
    }

    /// Whether a resize of the holdings in `tier` storage runs: of the
    /// bank's store, the experts' (until its advance finishes it) or a
    /// table's (until an advance reports it); of host RAM, the host tier's
    /// growth, its backing to its planned slots ([`ExpertBank::back_host`]),
    /// or its shrink until an advance reports it. Each store resizes on its
    /// own.
    fn running_in(&self, tier: BankTier) -> Result<bool, DomainError> {
        let finished = self
            .finished
            .lock()
            .expect("table resize outcome")
            .iter()
            .map(|resized| self.storage(resized.holding()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(finished.contains(&tier)
            || match tier {
                BankTier::Bank => self.bank.resizing(),
                BankTier::Host => self.bank.host_growing() || self.bank.host_backing(),
            })
    }

    /// Whether a growth may begin: no resize the owner began runs in any
    /// store. The host tier's backing is the open's, which a growth runs
    /// beside (the tier's target holds still while it runs, `ServedBank::targets`).
    fn growth_waits(&self) -> Result<bool, DomainError> {
        Ok(self.bank.resizing()
            || self.bank.host_growing()
            || !self.finished.lock().expect("table resize outcome").is_empty())
    }

    /// Resize table `index` to `records` records, now: the resize the next
    /// advance reports, `wake` completed at once.
    fn resize_table(
        &self,
        index: usize,
        records: u64,
        decided: Instant,
        queued: Duration,
        wake: CompletionWake,
    ) -> Result<BankStep, DomainError> {
        let held = &self.tables[index];
        let charged = || held.table.charged_bytes();
        let (before, from) = (charged(), held.table.records());
        // The resize is one change: the pool backs or returns its slots'
        // granules, a growth's held by the claim its caller holds for it, and
        // a shrink's cache holds no more than the slots left.
        let holding = BankHolding::Table { table: index };
        let tier = self.storage(holding)?;
        let (outcome, after, returned) = self.bank.cache.changes().clone().change(|_| {
            let outcome = held.table.resize(records).map_err(DomainError::invariant)?;
            let after = charged();
            let mut returned = 0;
            if after < before {
                self.bank.cache.fit(holding, self.above_floor(holding, held.table.records())?);
                returned = self.bank.return_freed(tier, before - after)?;
            }
            Ok::<_, DomainError>((outcome, after, returned))
        })?;
        let (to, done) = (held.table.records(), Instant::now());
        let times = ResizeTimes {
            decided,
            queued,
            planned: (done - decided).saturating_sub(queued),
            trips: Default::default(),
            prepared: done,
            installed: done,
            released: done,
        };
        let resized = match outcome {
            // A shrink needs no memory: its refusal breaks an invariant, as the bank's does.
            Err(refusal) if records < from => {
                return Err(DomainError::invariant(format!("a held table's storage refused a shrink: {refusal}")));
            }
            Err(refusal) => BankResized::GrowthRefused { holding, at: to, refusal },
            Ok(()) if after < before => BankResized::Shrunk { holding, from, to, released: before - after, returned, times },
            Ok(()) => BankResized::Grown { holding, from, to, grown: after - before, refused: None, times },
        };
        self.finished.lock().expect("table resize outcome").push_back(resized);
        wake.complete();
        Ok(BankStep::Begun(tier))
    }

    fn storage_overlap_per_layer(&self, read_line: Option<magnitude_cost_model::ReadLine>) -> Vec<f64> {
        let read_s_per_byte = read_line.map_or(0.0, |line| line.seconds_per_byte());
        let raw_slots = self.bank.slots();
        let host = self.bank.host_slots().max(self.bank.plan.host_slots);
        self.bank
            .plan
            .layers()
            .iter()
            .map(|layer| {
                let total = layer.experts;
                if read_s_per_byte <= 0.0 || total == 0 || layer.selected == 0 {
                    return 0.0;
                }
                let vram = self.bank.plan.layer_vram_slots(layer, raw_slots).min(total);
                let total_held = vram.saturating_add(host).min(total);
                if total_held >= total {
                    return 0.0;
                }
                // Conditional Zipf probability P(storage miss | VRAM miss) from the
                // canonical MissModel: reflects actual NVMe-backed miss share instead
                // of naive linear (E - V - H)/E, which severely overstates overlap
                // when Host RAM covers the hot working set (e.g. 386/512 -> >94% hit).
                let model = magnitude_cost_model::MissModel::of(total, layer.selected.min(total));
                let vram_miss = model.misses(vram as f64 / total as f64);
                let storage_miss = model.misses(total_held as f64 / total as f64);
                let storage_given_vram_miss = if vram_miss > 0.0 {
                    (storage_miss / vram_miss).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                storage_given_vram_miss * read_s_per_byte
            })
            .collect()
    }
}

impl ElasticBank for ServedBank {
    fn slots(&self) -> u64 {
        self.bank.slots()
    }

    #[cfg(test)]
    fn starve(&self, duration: std::time::Duration) -> bool {
        self.bank.starve(duration);
        true
    }

    /// Its tables resize on the domain's thread: only the bank's records
    /// rise off it.
    fn hold_rises(&self) -> std::sync::MutexGuard<'_, ()> {
        self.bank.hold_rises()
    }

    fn lines(&self) -> std::sync::Arc<[crate::assessment::BankLines]> {
        self.bank.lines()
    }

    fn price(&self, lines: Option<std::sync::Arc<[magnitude_cost_model::ExpertLines]>>, pass: Option<magnitude_cost_model::ExpertPass>, prices: Option<magnitude_cost_model::LaunchPrices>) {
        let shared = self.bank.watcher.shared();
        if let (Some(copy), Some(priced)) = (shared.copy(), lines.as_deref()) {
            let launch = prices.clone().or_else(|| shared.launch_prices());
            self.bank.transport.update_tier_service_prices(
                &copy,
                priced,
                launch.as_ref(),
                self.bank.slots(),
                self.bank.plan.selected(),
            );
        }
        shared.price(lines, pass, prices);
    }

    fn value(&self, value: crate::memory::ledger::Value) {
        self.bank.cache.value(value);
    }

    fn decided(&self, step: crate::experts::Step, request: crate::operation::RequestId, verdict: &crate::AheadVerdict) {
        self.bank.watcher.shared().decided(step, request, verdict);
    }

    fn discarded(&self, step: crate::experts::Step, request: crate::operation::RequestId) {
        self.bank.watcher.shared().discarded(step, request);
    }

    fn closed(&self, request: crate::operation::RequestId) {
        self.bank.watcher.shared().closed(request);
    }

    fn draft_window(&self, estimated_seconds: f64) {
        self.bank.watcher.shared().draft_window(estimated_seconds);
    }

    fn draft_tokens(&self, request: crate::operation::RequestId, tokens: &[crate::operation::TokenId]) {
        self.bank.watcher.shared().draft_tokens(request, tokens.to_vec());
    }

    fn stop_growths(&self) {
        // Both stores: a claim's hold would leave either one's slots waiting.
        self.bank.stop_growth(BankTier::Bank);
        self.bank.stop_growth(BankTier::Host);
    }

    fn hold_traffic(&self) -> crate::domain::TrafficHold {
        self.bank.watcher.shared().hold_traffic()
    }

    fn traffic_quiet(&self) -> bool {
        self.bank.watcher.shared().traffic_quiet()
    }

    fn wait_traffic_quiet(&self) -> Result<(), DomainError> {
        self.bank.watcher.shared().wait_traffic_quiet().map_err(DomainError::invariant)
    }

    fn tier_copy(&self, costs: &crate::assessment::TierCopyCosts) -> Result<(), DomainError> {
        // The grid first: a copy is priced only by the blocks the device
        // launches it with.
        self.bank
            .tier_copy_blocks(costs.blocks)
            .map_err(|error| DomainError::from_tensor("a list grid's blocks", error))?;
        let shared = self.bank.watcher.shared();
        if let Some(priced) = shared.priced() {
            let launch = shared.launch_prices();
            self.bank.transport.update_tier_service_prices(
                costs,
                &priced,
                launch.as_ref(),
                self.bank.slots(),
                self.bank.plan.selected(),
            );
        }
        shared.price_copy(costs);
        Ok(())
    }

    fn device_convert(&self, lines: &[magnitude_cost_model::RecordLine]) {
        self.bank.device_convert(lines);
    }

    #[cfg(test)]
    fn device_landed(&self) -> u64 {
        self.bank.watcher.shared().device_landed()
    }

    #[cfg(test)]
    fn resident_decodes(&self) -> u64 {
        self.bank.resident_decodes()
    }

    fn shrink(
        &self,
        holding: BankHolding,
        to: u64,
        between_flights: &mut dyn FnMut() -> Result<(), DomainError>,
        wake: CompletionWake,
    ) -> Result<BankStep, DomainError> {
        let kind = self.storage(holding)?;
        if holding == BankHolding::Host && (self.bank.host_backing() || self.bank.host_growing()) {
            tracing::info!("the host tier's growth stops at {} host slots for a shrink to {to}", self.bank.host_slots());
        }
        // A store's growth gives way to a shrink of its own memory, at its
        // next slot; a resize of it still running decides it again at a
        // later boundary. One of the other store's is no reason to wait.
        self.bank.stop_growth(kind);
        if self.running_in(kind)? {
            return Ok(BankStep::Running);
        }
        let from = self.size(holding);
        // The nearest size releasing storage, and the settled one past it:
        // at its floor, or settled at its size, the holding releases nothing.
        let Some(shallowest) = self.releasing(holding, from, 0)?.filter(|_| to < from) else {
            return Ok(BankStep::AtLimit);
        };
        let deepest = to.min(shallowest);
        let decided = Instant::now();
        // The bank's records shrink beside running steps, on every
        // placement: the watcher evicts none a step in flight writes or
        // reads in place, nothing moves, and their granules free behind the
        // last flight that read them. A table's resize runs between
        // flights: the queue drained, a step still running defers it.
        let step = match holding {
            BankHolding::Experts | BankHolding::Host => self.bank.shrink(kind, (shallowest, deepest), decided, Duration::ZERO)?,
            BankHolding::Table { table: index } => {
                between_flights()?;
                if !self.in_gap() {
                    return Ok(BankStep::Deferred);
                }
                return self.resize_table(index, deepest, decided, decided.elapsed(), wake);
            }
        };
        // Done at once: the next advance reports it.
        if let BankStep::Begun(_) = step {
            wake.complete();
        }
        Ok(step)
    }

    /// A shrink moves nothing, so no flight reads what a shrink's device
    /// work wrote: nothing to observe.
    fn carried(&self) -> Result<(), DomainError> {
        Ok(())
    }

    /// Each holding as its target reads it, the experts first, then the
    /// host tier, then each table: within a store they share its room in
    /// that order. Each holding grows up to its structural ceiling as room
    /// allows (the host tier held still while its backing to its planned slots
    /// runs, and none beside a whole device bank).
    fn targets(&self) -> Result<Vec<HoldingTarget<'_>>, DomainError> {
        let plan = &self.bank.plan;
        let counts = &self.bank.counts;
        let bank_block = plan.tier_block_bytes(BankTier::Bank);
        let floor = counts.floor();
        let owed_for = |holding: BankHolding, above: u64, block: u64| -> u64 {
            let claimed = self.bank.cache.owed(holding, above);
            let shed = self.bank.cache.shortage_shed(holding, above, claimed);
            if claimed > 0 {
                claimed.saturating_add(shed)
            } else if shed >= block {
                shed
            } else {
                0
            }
        };
        let at = self.bank.slots();
        let mut targets = vec![HoldingTarget {
            holding: BankHolding::Experts,
            tier: self.storage(BankHolding::Experts)?,
            at,
            owed: owed_for(BankHolding::Experts, self.above_floor(BankHolding::Experts, at)?, bank_block),
            prefill_reserve: plan.prefill_idle_class_bytes,
            shape: BankShape::new(bank_block, floor, plan.ceiling, plan.ceiling),
            charge: Box::new(move |slots| counts.resident_charge(slots)),
        }];
        if let Some((host, ceiling)) = self.bank.host_tier() {
            assert!(plan.tiered(), "invariant violated: a host tier beside a plan without its pool");
            let host_block = plan.tier_block_bytes(BankTier::Host);
            let sat = counts.host_saturation_at(at);
            let mut bound = match self.bank.host_backing() {
                true => host,
                false => ceiling.min(sat),
            };
            if let Some(device_room) = self.bank.device.host_tier_headroom() {
                bound = bound.min(self.device_host_slots(ceiling, device_room).max(host));
            }
            targets.push(HoldingTarget {
                holding: BankHolding::Host,
                tier: self.storage(BankHolding::Host)?,
                at: host,
                owed: owed_for(BankHolding::Host, self.above_floor(BankHolding::Host, host)?, host_block),
                prefill_reserve: 0,
                shape: BankShape::host(host_block, ceiling, bound, plan.whole_at(at)),
                charge: Box::new(move |slots| counts.host_charge(slots)),
            });
        }
        for (index, held) in self.tables.iter().enumerate() {
            let holding = BankHolding::Table { table: index };
            let tier = self.storage(holding)?;
            let (block, granule) = (plan.table_block(), plan.table_granule());
            let records = held.table.records();
            let ceiling = held.plan.records.get();
            let table_floor = self.floor(holding);
            targets.push(HoldingTarget {
                holding,
                tier,
                at: records,
                owed: owed_for(holding, self.above_floor(holding, records)?, block.held),
                prefill_reserve: 0,
                shape: BankShape::new(block.held, table_floor, ceiling, ceiling),
                charge: Box::new(move |records| {
                    crate::planning::BankTable::charge(block, granule, records).expect("invariant violated: a table's charge fits u64 at every size it holds")
                }),
            });
        }
        Ok(targets)
    }

    #[cfg(test)]
    fn released_to(&self, bytes: u64) -> Result<Option<u64>, DomainError> {
        self.releasing(BankHolding::Experts, self.bank.slots(), bytes)
    }

    fn live(&self) -> Option<LiveDecode> {
        self.bank.watcher.shared().live()
    }

    fn live_steps(&self) -> u64 {
        self.bank.watcher.shared().live_steps()
    }

    fn host_slots(&self) -> u64 {
        self.bank.host_slots()
    }

    fn measured(&self) -> Option<crate::experts::Measured> {
        self.bank.watcher.shared().measured()
    }

    fn bank_epoch(&self) -> u64 {
        self.bank.watcher.shared().bank_epoch()
    }

    fn regime_epoch(&self) -> u64 {
        self.bank.watcher.shared().regime_epoch()
    }

    fn structural_regime_epoch(&self) -> u64 {
        self.bank.watcher.shared().structural_regime_epoch()
    }

    fn streamed_layers(&self, lines: Arc<[magnitude_cost_model::ExpertLines]>) -> magnitude_cost_model::StreamedLayers {
        self.bank.plan.streamed_layers(lines)
    }

    fn grow(&self, ledgers: &DeviceLedgers, holding: BankHolding, to: u64, wake: CompletionWake) -> Result<BankStep, DomainError> {
        if self.growth_waits()? {
            return Ok(BankStep::Running);
        }
        let tier = self.storage(holding)?;
        if let Some(pool) = self.bank.pool_releasing(tier) {
            pool.wake_on_release(move || wake.complete());
            return Ok(BankStep::Running);
        }
        let at = self.size(holding);
        if to <= at {
            return Ok(BankStep::AtLimit);
        }
        // The growth's right to its memory first: none, and claims took the
        // room since the target was derived, so the next follow derives it
        // again.
        let from = self.holding_charge(holding, at)?;
        let bytes = self.holding_charge(holding, to)? - from;
        let ledger = ledgers.of(tier);
        let Ok(claim) = ledger.change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::Records, bytes)) else {
            return Ok(BankStep::Deferred);
        };
        // Held before the growth begins: each slot's backing is charged to
        // it as one change with the slot (`grow_by_slots`), a table's with
        // its resize ([`Self::resize_table`]).
        self.bank.cache.grow(holding, claim);
        let step = match holding {
            BankHolding::Experts => self.bank.grow(to, ledger.clone(), wake),
            BankHolding::Table { table: index } => self.resize_table(index, to, Instant::now(), Duration::ZERO, wake),
            BankHolding::Host => self.bank.grow_host(to, ledger.clone(), wake),
        };
        if !matches!(step, Ok(BankStep::Begun(_))) {
            self.bank.cache.abandon(holding);
        }
        step
    }

    fn holding_storage(&self, holding: BankHolding) -> Result<BankTier, DomainError> {
        self.storage(holding)
    }

    /// The records' resize advances at every boundary (a shrink's release
    /// is due at one), whatever else finished: one finished resize is
    /// reported a boundary, the others at the next.
    fn advance(&self, _wake: CompletionWake) -> Result<Option<BankResized>, DomainError> {
        let finished = match self.bank.advance()? {
            Some(finished) => Some(finished),
            None => match self.bank.advance_host()? {
                Some((finished, true)) => Some(finished),
                // The host tier's backing at open settles its cache entry alone.
                Some((backed, false)) => {
                    self.bank.cache.settle(&backed);
                    if matches!(backed, BankResized::GrowthRefused { .. } | BankResized::Grown { refused: Some(_), .. }) {
                        self.bank.watcher.shared().record_growth_refusal();
                    }
                    self.bank.cache.fit(BankHolding::Host, self.above_floor(BankHolding::Host, self.bank.host_slots())?);
                    self.finished.lock().expect("table resize outcome").pop_front()
                }
                None => self.finished.lock().expect("table resize outcome").pop_front(),
            },
        };
        if let Some(resized) = &finished {
            self.bank.cache.settle(resized);
            if matches!(resized, BankResized::GrowthRefused { .. } | BankResized::Grown { refused: Some(_), .. }) {
                self.bank.watcher.shared().record_growth_refusal();
            }
            if let BankResized::Grown { holding, .. } = *resized {
                self.bank.cache.fit(holding, self.above_floor(holding, self.size(holding))?);
            }
        }
        Ok(finished)
    }

    fn running_begun(&self) -> Option<crate::domain::RunningBegun> {
        self.bank.take_running_begun()
    }

    fn in_gap(&self) -> bool {
        self.bank.watcher.shared().in_gap()
    }

    fn wants_gap(&self) -> bool {
        self.bank.watcher.shared().policy_staged()
    }

    fn cover(&self) -> crate::ExpertCover {
        self.bank.watcher.shared().cover()
    }

    fn wait_covered(&self) -> Result<(), DomainError> {
        self.bank.watcher.shared().wait_covered().map_err(DomainError::invariant)
    }

    fn residency(&self) -> Result<ExpertResidency, DomainError> {
        let tables = self
            .tables
            .iter()
            .map(|held| {
                Ok(TableResidency {
                    records: held.table.records(),
                    floor: held.plan.floor,
                    ceiling: held.plan.records,
                    bytes: held.table.charged_bytes(),
                    last_resize: *held.last_resize.lock().expect("a table's last resize"),
                })
            })
            .collect::<Result<Vec<_>, DomainError>>()?;
        Ok(ExpertResidency { tables, ..self.bank.residency()? })
    }

    fn record_resize(&self, holding: BankHolding, resize: BankResize) {
        match holding {
            BankHolding::Table { table } => {
                let held = self.tables.get(table).expect("a resized table is one the bank holds");
                *held.last_resize.lock().expect("a table's last resize") = Some(resize);
            }
            BankHolding::Experts => self.bank.record_resize(super::BankSlots::Experts, resize),
            BankHolding::Host => self.bank.record_resize(super::BankSlots::Host, resize),
        }
    }
}
