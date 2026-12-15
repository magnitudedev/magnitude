//! A streamed load's expert bank on the device: each group's records, a
//! slab store in the device's granule pool, every layer's and group's
//! words, the staging, and a discrete device's host tier in a pool of host
//! storage, all allocated at load and empty (no warming), and the watcher
//! that serves its steps.

mod open;
#[cfg(test)]
pub(in crate::experts) use open::group_tier_reserve;
mod resize;
mod served;
pub(crate) mod derived;
pub(crate) mod cache;

pub use super::watcher::{GroupLend, ExpertCosts, GroupCost, GroupLayer, LayerTimeline, Span, StepTimeline, LayerCost, LayerExperts, RecordedRoutes, RoutedStep, StepCost, STEP_TRACE};
pub(crate) use super::watcher::{ExpertStep, Recording, StepFailure, StepRoute, StepTiming};
use super::watcher::{PlacedLayerWords, PlacedWords, Watcher};
use super::Words;
use crate::planning::{BankLayout, BankPart, BankTier, ExpertBankPlan, PlacedAllocations, RecordTensors, RoutedTensor};
use crate::domain::{BankResize, DomainError, ExpertResidency, HostResidency};
use magnitude_family_contracts::{WeightRole, WeightScope};
use seismic::{Device, Tensor};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use super::{copies, HostCompute, Machine};
pub(crate) use resize::LiveBankStep;
pub(in crate::experts) use resize::Stores;
use resize::{Commitment, HostTier};
use crate::storage_thread::StorageThread;
pub use open::LoadPools;
pub(crate) use served::ServedBank;

/// Lightweight per-stack import descriptors retained on `may_hold_homes()`
/// elastic banks (`!plan.resident`) so post-startup settlement and post-shrink
/// regrowth can import missing experts directly into `home(stack) + expert`
/// via the bounded `<= 16 MiB` native import path (`import_expert_ranges_bounded`).
pub(crate) struct HomeRegionImport {
    pub(crate) region: usize,
    pub(crate) weight: crate::WeightPlan,
    pub(crate) stored: crate::Stored,
    pub(crate) entry: crate::native::AttestedImport,
}

pub(crate) struct HomeStackImport {
    pub(crate) group: usize,
    pub(crate) rep_layer: usize,
    pub(crate) home: u64,
    pub(crate) regions: Vec<HomeRegionImport>,
}

pub(crate) struct HomeImporter {
    /// Indexed by physical stack id (`0..stack_count`).
    pub(crate) stacks: Vec<HomeStackImport>,
}

/// Proof token that all mandatory load-phase allocations, uploads,
/// `bind_head`, `measure_load`, and `warm_up` have completed.
///
/// Constructible only at the single end-of-load barrier (`assemble_domain` for
/// `P = 1`, `ShardedMeshExecutor::load` for `P >= 2`, and test harnesses after
/// domain construction) and passed to `seal_load` to transition every
/// `ExpertBank` from `BankPhase::Loading` to `BankPhase::Serving`.
#[derive(Clone, Copy, Debug)]
pub struct LoadComplete(());

impl LoadComplete {
    /// Mint the load-completion seal once all committed load-phase work
    /// (target/head/vision uploads, domain state, pricing, and warmup) has
    /// finished.
    pub fn sealed() -> Self {
        Self(())
    }
}

/// Lifecycle phase of an [`ExpertBank`]:
/// - [`Self::Loading`]: streamed banks open strictly at `plan.floor()`;
///   elastic growth (`grow`, `grow_host`) and post-load host-tier backing
///   (`begin_host_backing`) are forbidden by construction.
/// - [`Self::Serving`]: entered only via [`ExpertBank::seal_load`]; elastic
///   device and host growth are permitted under the ledger's budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BankPhase {
    Loading,
    Serving,
}

const PHASE_LOADING: u8 = 0;
const PHASE_SERVING: u8 = 1;

/// The holdings the bank itself resizes (`BankHolding`): its experts'
/// slots and its host tier's host slots. A stored table's records are the
/// served bank's (`ServedBank`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum BankSlots {
    Experts,
    Host,
}

/// A stored table the bank holds: its plan and the table.
pub(crate) struct HeldTable {
    pub plan: crate::planning::BankTable,
    pub table: Arc<crate::stored_table::StoredTable>,
    /// Its records' last finished resize ([`ElasticBank::record_resize`]).
    pub last_resize: Mutex<Option<BankResize>>,
}

/// Write `blocks` as the first word of a list copy's `grid`, which is its
/// blocks: its row's threadgroups.
fn write_blocks(grid: &seismic::Tensor, blocks: u32) -> Result<(), seismic::TensorError> {
    let mut words = [0u8; 12];
    words[0..4].copy_from_slice(&(blocks as i32).to_le_bytes());
    words[4..8].copy_from_slice(&0i32.to_le_bytes());
    words[8..12].copy_from_slice(&1i32.to_le_bytes());
    grid.clone().write_from_host(&words)
}

/// A staging pool's conveyor, a view of the lender's lent records, which
/// reads land in, the converts read in place, and the scratch rounds' waits
/// bind as the host's (`BankPart::Conveyor`).
struct PoolConveyor {
    conveyor: Tensor,
}

pub(crate) struct ExpertBank {
    /// Every allocation the plan lays out (`ExpertBankPlan::layout`).
    layout: BankLayout<Tensor>,
    /// The placed parts' words of the floor's one place, held for the load,
    /// and those of a group's more places while one holds them
    /// (`Self::hold_places`), which every step binds then.
    floor: PlacedAllocations<Tensor>,
    held: Mutex<Option<PlacedAllocations<Tensor>>>,
    /// The device the bank's words are held on.
    device: Device,
    /// Each layer's home records of each routed tensor, of a bank planned
    /// whole (`ExpertBankPlan::resident`): the leading view of its
    /// experts from its home record in its group's records, where a whole
    /// bank holds expert `e` at record `home + e`, which its resident form
    /// reads in place (`WeightPart::Home`). A view of its store's region,
    /// which reaches whatever records the store holds; bound, it is read
    /// only while the bank is whole, and so held.
    homes: Option<Vec<RecordTensors<Tensor>>>,
    /// The decode steps begun resident ([`Self::resident_decodes`]).
    #[cfg(test)]
    resident_decodes: std::sync::atomic::AtomicU64,
    /// Each group's records' store in the device's pool
    /// (`BankAllocation::Records`): what the bank's slots commit.
    stores: Arc<Stores>,
    /// Direct handle to the host tier's slab stores (same `Arc<Stores>` as
    /// `host.stores`), so prefill DMA resolves slab views without locking
    /// `host` during background host-tier resizes.
    host_stores: Option<Arc<Stores>>,
    /// A host tier's records' stores and the host slots they commit; none
    /// on unified memory.
    host: Option<Mutex<HostTier>>,
    /// Whether post-startup host-tier backing (`ExpertBank::begin_host_backing`)
    /// has already been started; makes `begin_host_backing` idempotent across
    /// both `P = 1` (`ServedBank`) and `P >= 2` (`ShardedMeshExecutor`).
    host_backing_started: std::sync::atomic::AtomicBool,
    watcher: Watcher,
    /// Each streamed layer's lines as the load measured them
    /// (`assessment::BankLines::of_bank`), each sited layer's CPU lines and
    /// each layer's landing line among them where the bank measured them.
    lines: std::sync::Arc<[crate::assessment::BankLines]>,
    /// What the bank commits, and the resize running.
    commitment: Mutex<Commitment>,
    /// Its experts' slots' last finished resize
    /// ([`ElasticBank::record_resize`]).
    last_resize: Mutex<Option<BankResize>>,
    /// The thread its records' growths claim their storage on (a host
    /// tier's runs on its own, `HostTier::thread`).
    resize_thread: StorageThread,
    /// Held across every rise of the bank's charge off the domain's thread
    /// ([`Self::hold_rises`]).
    rises: Arc<Mutex<()>>,
    /// The plan the bank opened with: its ceiling, its granule and its
    /// layout.
    plan: ExpertBankPlan,
    /// What the plan derives of each count the bank may hold, derived as it
    /// opened (`ExpertBankPlan::counts`): its floor, and each group's
    /// records and their charge at any slots or host slots.
    counts: Arc<crate::planning::BankCounts>,
    /// Its cache on its stores' ledgers, which each growth's slots are
    /// recorded allocated in as their storage is backed, on the resize
    /// thread ([`resize::grow_by_slots`]).
    pub(super) cache: Arc<cache::BankCache>,
    /// Unified copy-engine-first `ExpertTransport` owning `LinkMover` hint
    /// tracking and streamed layer leases.
    transport: Arc<super::transport::ExpertTransport>,
    /// Single-owner device-VRAM mirror of `policy`, `tier`, and `map` words
    /// `0..5` on discrete CUDA (`None` on unified-memory / non-CUDA backends).
    mirror: Option<Arc<super::mirror::DeviceTableMirror>>,
    /// Bounded disk importer for elastic `may_hold_homes()` banks (`!plan.resident`).
    home_importer: Option<Arc<HomeImporter>>,
    /// Ledger reclaimer holding the `CacheKind::Table` claim for pageable
    /// `HostOverflow` RAM beyond the driver's pinned host-tier aperture.
    overflow_reclaimer: Mutex<Option<Arc<super::overflow::HostOverflowReclaimer>>>,
    /// Hard load-phase barrier (`PHASE_LOADING` until [`Self::seal_load`] is
    /// called with [`LoadComplete`], then `PHASE_SERVING`).
    phase: std::sync::atomic::AtomicU8,
}

/// The threads a bank's resizes keep busy beside decode: the host tier's
/// [`StorageThread`], which backs the tier beside early decode; its records'
/// own runs only a resize's storage work, never for a decode's length.
pub(in crate::experts) const RESIZE_THREADS: usize = 1;

impl Drop for ExpertBank {
    /// A running growth ends at its next slot, so the resize thread, which
    /// the bank's fields join as they drop, backs nothing more for a bank
    /// that is gone.
    fn drop(&mut self) {
        if let Some(reclaimer) = self.overflow_reclaimer.lock().expect("overflow reclaimer").take() {
            reclaimer.release_claim();
        }
        for tier in BankTier::ALL {
            self.stop_growth(tier);
        }
    }
}

impl ExpertBank {
    /// Starve the load's host for `duration` from now: its pulse does not
    /// beat and no answer is written meanwhile, so a wait that spins then
    /// ends before its answer (a test's; `Pulse::starve`).
    #[cfg(test)]
    pub(crate) fn starve(&self, duration: std::time::Duration) {
        self.watcher.starve(duration);
    }

    /// Import every expert of a whole bank (`ExpertBankPlan::whole`) into
    /// its home record before any step, as the watcher started holding it:
    /// each layer's stack of each routed tensor by `import` (its resident
    /// plan and the records it lands in, as the resident stack's
    /// `[E, N, K]`).
    pub fn import_whole(
        &self,
        import: &mut dyn FnMut(
            &crate::WeightPlan,
            &Tensor,
            &dyn Fn(u64) -> Result<Tensor, String>,
        ) -> Result<(), String>,
    ) -> Result<(), String> {
        let homes = self.homes.as_ref().ok_or("a whole bank's import beside no home records")?;
        for (index, (layer, homes)) in self.plan.layers().iter().zip(homes).enumerate() {
            if index != self.plan.stack_representative(layer.physical_stack) {
                continue;
            }
            let first = self.plan.home(index);
            for ((kind, home), (_, resident)) in homes.iter().zip(layer.resident.iter()) {
                let region = self
                    .plan
                    .regions(layer.group)
                    .iter()
                    .position(|(of, _)| *of == kind)
                    .ok_or("a home record of a tensor its group's regions lack")?;
                import(resident, home, &|expert| {
                    let slot = usize::try_from(first + expert)
                        .map_err(|_| "an expert record exceeds the host".to_owned())?;
                    self.stores
                        .view(layer.group, region, slot)
                        .ok_or_else(|| format!("home record {slot} of group {} is not held", layer.group))
                })?;
            }
        }
        Ok(())
    }


    /// The plan the bank opened with.
    pub fn plan(&self) -> &ExpertBankPlan {
        &self.plan
    }

    /// Current lifecycle phase (`BankPhase::Loading` until [`Self::seal_load`]).
    pub(crate) fn phase(&self) -> BankPhase {
        match self.phase.load(Ordering::Acquire) {
            PHASE_SERVING => BankPhase::Serving,
            _ => BankPhase::Loading,
        }
    }

    /// Whether load completion has been sealed (`BankPhase::Serving`).
    pub(crate) fn is_serving(&self) -> bool {
        self.phase() == BankPhase::Serving
    }

    /// Transition this bank from [`BankPhase::Loading`] to [`BankPhase::Serving`]
    /// once all mandatory load-phase allocations, uploads, `bind_head`,
    /// `measure_load`, and `warm_up` have finished. Idempotent.
    pub(crate) fn seal_load(&self, _seal: LoadComplete) {
        self.phase.store(PHASE_SERVING, Ordering::Release);
    }

    /// Whether every streamed layer currently has `POLICY_WHOLE == 1` published
    /// (every expert seated at `home(stack) + expert` and dispatching
    /// `RunStage::Resident`).
    pub(crate) fn all_whole_published(&self) -> bool {
        self.watcher.shared().all_whole_published()
    }

    /// Whether this elastic bank has grown enough backed VRAM records for at
    /// least one group to fit all of its experts (`group_fits_all_experts`)
    /// while `POLICY_WHOLE` is not yet published across all layers.
    pub(crate) fn needs_rehome(&self) -> bool {
        if !self.is_serving() || !self.plan.may_hold_homes() || self.all_whole_published() {
            return false;
        }
        let slots = self.slots();
        (0..self.plan.groups().len()).any(|group| {
            let total_experts: u64 = self.plan.member_experts(group).sum();
            total_experts > 0 && self.counts.records_at(group, slots) >= total_experts
        })
    }

    /// At a quiet step boundary (`steps_idle()`), rehome displaced experts to
    /// `home(stack) + expert` (zero-copy pointer swaps for `>= lent`, wave
    /// copies for `0..lent`) and load any missing experts directly into their
    /// home slots (from `HostTier` first on discrete GPUs, then bounded
    /// `<= 16 MiB` disk import), publishing `POLICY_WHOLE = 1` and syncing
    /// `DeviceTableMirror`.
    ///
    /// When `allow_disk_fill` is `false` (during active request decode), any
    /// group requiring synchronous SSD reads (`!plan.from_disk.is_empty()`) is
    /// skipped so decode never stalls on disk I/O; groups whose missing experts
    /// are already resident in VRAM or `HostTier` still rehome immediately.
    /// On tiered banks while `HostTier` is actively growing (`host_growing()`),
    /// disk fills are likewise deferred until `HostTier` lands.
    pub(crate) fn rehome_and_fill_homes(
        &self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        allow_disk_fill: bool,
    ) -> Result<bool, String> {
        if !self.needs_rehome() || !self.watcher.shared().in_gap() {
            return Ok(false);
        }
        let allow_disk = allow_disk_fill && !(self.plan.tiered() && self.host_growing());
        let changed = self.watcher.shared().run_rehome_transaction(|plans, committed| {
            ledgers.with_transient_charges(&self.device, crate::memory::ledger::CommittedKind::Upload, |charges| {
                let mut transfer: Option<seismic::Transfer> = None;
                for plan in plans {
                    if !allow_disk && !plan.from_disk.is_empty() {
                        continue;
                    }
                    let group = plan.group;
                    committed.push(super::watcher::CommittedGroupRehome {
                        group,
                        moved: Vec::new(),
                        loaded: Vec::new(),
                    });
                    let group_commit = committed.last_mut().expect("just pushed");
                    if !plan.moved.is_empty() {
                        let slot_moves: Vec<(usize, usize)> =
                            plan.moved.iter().map(|&(_, old, new)| (old, new)).collect();
                        self.stores
                            .permute_slots(group, &slot_moves, plan.free_slot, charges)
                            .map_err(|error| format!("rehome permute_slots failed for group {group}: {error}"))?;
                        group_commit.moved = plan.moved.clone();
                    }
                if !plan.from_host.is_empty() {
                    if let Some(host_stores) = &self.host_stores {
                        if transfer.is_none() {
                            transfer = Some(
                                seismic::Transfer::new(&self.device)
                                    .map_err(|error| format!("rehome host->bank transfer open failed: {error}"))?,
                            );
                        }
                        let transfer = transfer.as_ref().expect("transfer initialized");
                        let region_count = self.stores.region_count(group);
                        const BATCH_EXPERTS: usize = 64;
                        for chunk in plan.from_host.chunks(BATCH_EXPERTS) {
                            let mut pairs: Vec<(Tensor, Tensor)> = Vec::with_capacity(chunk.len() * region_count);
                            for &(_, host_rec, home_slot) in chunk {
                                for region in 0..region_count {
                                    let src = host_stores
                                        .view(group, region, host_rec as usize)
                                        .ok_or_else(|| format!("host record {host_rec} of group {group} region {region} not held"))?;
                                    let dst = self
                                        .stores
                                        .view(group, region, home_slot)
                                        .ok_or_else(|| format!("home record {home_slot} of group {group} region {region} not held"))?;
                                    pairs.push((src, dst));
                                }
                            }
                            let items: Vec<seismic::TransferItem<'_>> = pairs
                                .iter()
                                .map(|(src, dst)| {
                                    seismic::TransferItem::Run(seismic::TransferRun {
                                        source: src,
                                        source_offset: 0,
                                        destination: dst,
                                        destination_offset: 0,
                                        bytes: src.byte_len(),
                                    })
                                })
                                .collect();
                            let ticket = transfer
                                .copy(&items)
                                .map_err(|error| format!("rehome host->bank copy failed for group {group}: {error}"))?;
                            let done = transfer
                                .wait(ticket, std::time::Duration::from_secs(60))
                                .map_err(|error| format!("rehome host->bank wait failed for group {group}: {error}"))?;
                            if !done {
                                return Err(format!("rehome host->bank copy timed out for group {group}"));
                            }
                            group_commit
                                .loaded
                                .extend(chunk.iter().map(|&(staged, _, home_slot)| (staged, home_slot)));
                        }
                    }
                }
                if !plan.from_disk.is_empty() {
                    let importer = self
                        .home_importer
                        .as_ref()
                        .ok_or_else(|| format!("rehome disk import requested for group {group} without HomeImporter"))?;
                    let homes = self
                        .homes
                        .as_ref()
                        .ok_or_else(|| format!("rehome disk import requested for group {group} without homes"))?;
                    for (stack, experts) in &plan.from_disk {
                        if experts.is_empty() {
                            continue;
                        }
                        let stack_import = importer
                            .stacks
                            .get(*stack)
                            .ok_or_else(|| format!("rehome disk import stack {stack} out of range"))?;
                        let mut ranges: Vec<(u64, u64)> = Vec::new();
                        for &e in experts {
                            match ranges.last_mut() {
                                Some((_, end)) if *end == e => *end = e + 1,
                                _ => ranges.push((e, e + 1)),
                            }
                        }
                        let first = stack_import.home;
                        let home_tensors = &homes[stack_import.rep_layer];
                        for region_import in &stack_import.regions {
                            let (_, home_tensor) = home_tensors
                                .iter()
                                .nth(region_import.region)
                                .ok_or_else(|| format!("home tensor missing for stack {stack} region {}", region_import.region))?;
                            let region = region_import.region;
                            crate::programs::native_import::import_expert_ranges_bounded(
                                &region_import.entry,
                                charges,
                                &region_import.weight,
                                &region_import.stored,
                                home_tensor,
                                &ranges,
                                &|expert| {
                                    let slot = usize::try_from(first + expert)
                                        .map_err(|_| "an expert record exceeds the host".to_owned())?;
                                    self.stores
                                        .view(stack_import.group, region, slot)
                                        .ok_or_else(|| format!("home record {slot} of group {} is not held", stack_import.group))
                                },
                            )?;
                        }
                        let first_usize = usize::try_from(first)
                            .map_err(|_| "an expert record exceeds the host".to_owned())?;
                        group_commit
                            .loaded
                            .extend(experts.iter().map(|&e| ((*stack, e as usize), first_usize + e as usize)));
                    }
                }
            }
            Ok(())
            })
        })?;
        if changed {
            if let Some(mirror) = &self.mirror {
                mirror.sync()?;
            }
            tracing::info!(
                slots = self.slots(),
                max_slots = self.plan.max_slots(),
                all_whole = self.all_whole_published(),
                "rehomed elastic expert bank into home records"
            );
        }
        Ok(changed)
    }

    /// A tier copy takes `blocks` from now on (`assessment::TierCopyCosts`,
    /// which the job measured).
    pub fn tier_copy_blocks(&self, blocks: u32) -> Result<(), seismic::TensorError> {
        write_blocks(&self.layout.load.tier_grid, blocks)
    }

    /// Unified copy-engine-first [`super::transport::ExpertTransport`].
    pub(crate) fn transport(&self) -> &Arc<super::transport::ExpertTransport> {
        &self.transport
    }

    /// Seismic runtime `DeviceReaper` + `RingHandle` transport surface
    /// shared with [`Self::transport`].
    pub(crate) fn stream_rings(&self) -> &Arc<super::stream_ring::ExpertTransportRings> {
        self.transport.stream_rings()
    }

    /// Resolve rank-local absent routes from the signalled selector.
    /// The watcher pins held hits and claims destinations before the read
    /// engine fills their payloads. An unpublished claim aborts on failure.
    pub(crate) fn stage_file_landing(
        self: &Arc<Self>,
        step_id: u64,
        scope: WeightScope,
        routes: &Tensor,
        sources: &Tensor,
        planes: &super::transport::FileLandingPlanes,
        tier_demand: Option<&super::transport::TierDemand>,
    ) -> Result<(u16, Option<super::transport::ClaimedLandingCommit>), String> {
        let layer_idx = self.streamed_layer(scope)?;
        let bank_layer = &self.plan.layers()[layer_idx];
        let group = bank_layer.group;
        // The compute queue may already be waiting on this exact ticket.
        // Every host plane is mapped at binding, so no access queues a copy.
        let read_tensor_nonblocking = |t: &Tensor, label: &str| -> Result<Vec<u8>, String> {
            let len = usize::try_from(t.byte_len())
                .map_err(|_| format!("FileLanding {label} byte_len overflow"))?;
            let mut buf = vec![0u8; len];
            // SAFETY: routes and sources are shared. The selector's release
            // signal precedes this read and landing cannot start until Ready.
            unsafe {
                t.read_shared(0, &mut buf)
                    .map_err(|e| format!("FileLanding read_shared {label}: {e}"))?;
            }
            Ok(buf)
        };
        let write_tensor_nonblocking = |t: &Tensor, bytes: &[u8], label: &str| -> Result<(), String> {
            // SAFETY: metadata and patched slots are shared. Prior consumers
            // retired before this signal, and the next reader waits on Ready.
            unsafe {
                t.write_shared(0, bytes)
                    .map_err(|e| format!("FileLanding write_shared {label}: {e}"))
            }
        };

        let route_bytes = read_tensor_nonblocking(routes, "routes")?;
        let source_bytes = read_tensor_nonblocking(sources, "sources")?;
        let route_vals: Vec<u32> = route_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let source_vals: Vec<i32> = source_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        if route_vals.len() != source_vals.len() {
            return Err(format!(
                "FileLanding routes/sources length mismatch ({} != {})",
                route_vals.len(),
                source_vals.len()
            ));
        }

        let mut live_hit_slots: Vec<usize> = Vec::new();
        let mut unique_misses: Vec<usize> = Vec::new();
        for (&exp, &src_slot) in route_vals.iter().zip(source_vals.iter()) {
            if src_slot >= 0 {
                let s = src_slot as usize;
                if !live_hit_slots.contains(&s) {
                    live_hit_slots.push(s);
                }
            } else if src_slot == -1 {
                let e = exp as usize;
                if !unique_misses.contains(&e) {
                    unique_misses.push(e);
                }
            }
        }
        if unique_misses.is_empty() {
            return Ok((0, None));
        }

        if let Some(original) = tier_demand {
            let commit = self.watcher.copy_tier_demand(self.clone(), layer_idx, &unique_misses, original)?;
            let copied = commit.as_ref().map_or(&[][..], |claim| claim.destinations());
            let mut slots = Vec::with_capacity(source_bytes.len());
            for (&expert, &src) in route_vals.iter().zip(&source_vals) {
                let expert = expert as usize;
                let slot = if src == -1 {
                    original.landed(expert, copied)
                } else {
                    src
                };
                slots.extend_from_slice(&slot.to_le_bytes());
            }
            write_tensor_nonblocking(&planes.landed_slots, &slots, "tier demand slots")?;
            // No file-conversion items. The copy watch fenced every byte
            // before this Ready, and the step still owns all destinations.
            return Ok((0, commit));
        }

        // Protect time-critical file reads against speculative promotions.
        let _demand = self.transport.enter_demand_flight();
        let (plan, hit_leases, host_hits) = self.watcher.claim_file_landing_slots(
            step_id,
            group,
            layer_idx,
            unique_misses,
            &live_hit_slots,
        )?;
        let held_hits = plan.held_hits;
        let commit = super::transport::ClaimedLandingCommit::unpublished(
            Arc::clone(self),
            plan.new_claims,
            hit_leases,
            host_hits,
        );
        let new_claims = commit.destinations();

        let land_l = planes.landing_meta.extents().first().copied().unwrap_or(0) as usize;
        let land_v = planes.staging_up.extents().first().copied().unwrap_or(0) as usize;
        if land_v == 0 || land_l == 0 {
            return Err("FileLanding staging capacity is zero".to_owned());
        }
        let header_capacity = usize::from(seismic::kernel::ChannelHeaderWord::MAX_READY_ITEMS);
        if new_claims.len() > land_v.min(land_l).min(header_capacity) {
            return Err(format!(
                "FileLanding staging capacity exceeded (new_claims={}, V={land_v}, L={land_l}, header={header_capacity})",
                new_claims.len()
            ));
        }

        let mut meta_buf = vec![-1i32; land_l * 2];
        let mut landed_slots_buf = vec![-1i32; source_vals.len()];

        let mut slot_by_exp: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::with_capacity(held_hits.len() + new_claims.len());
        for &(exp, slot) in &held_hits {
            slot_by_exp.insert(exp, slot);
        }

        // A late hit needs a slot patch, never a file read or a rewrite.
        if !new_claims.is_empty() {
            self.watcher.read_file_landing(step_id, layer_idx, new_claims, planes)?;
            for (row, &(_, slot, (_, expert))) in new_claims.iter().enumerate() {
                slot_by_exp.insert(expert, slot);
                meta_buf[row * 2] = row as i32;
                meta_buf[row * 2 + 1] = slot as i32;
            }
        }

        for (idx, (&exp, &src_slot)) in route_vals.iter().zip(source_vals.iter()).enumerate() {
            if src_slot == -1 {
                if let Some(&dst_slot) = slot_by_exp.get(&(exp as usize)) {
                    landed_slots_buf[idx] = dst_slot as i32;
                }
            }
        }

        let meta_bytes: Vec<u8> = meta_buf.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_tensor_nonblocking(&planes.landing_meta, &meta_bytes, "landing_meta")?;
        let slots_bytes: Vec<u8> = landed_slots_buf
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        write_tensor_nonblocking(&planes.landed_slots, &slots_bytes, "landed_slots")?;
        let staged_count = new_claims.len() as u16;
        Ok((staged_count, Some(commit)))
    }

    /// Promote completed `FileLanding` slots `DemandLanding -> Held` and
    /// publish them in `SlotMap` once the GPU step has finished cleanly.
    pub(crate) fn commit_file_landing(
        &self,
        claimed: &[(usize, usize, super::staging::Staged)],
    ) {
        self.watcher.commit_file_landing_slots(claimed);
    }

    /// Abort pre-publication (or post-proven-GPU-completion) failed
    /// `FileLanding` slots `DemandLanding -> Free`.
    pub(crate) fn abort_file_landing(&self, claimed: &[(usize, usize, super::staging::Staged)]) {
        self.watcher.abort_file_landing_slots(claimed);
    }

    /// Quarantine post-publication uncertain/faulted `FileLanding`
    /// destination slots: marks every destination permanently quarantined in
    /// `ExpertTransport` AND keeps them in `Record::DemandLanding` (never
    /// `Free` or `Held`) so no subsequent step can reuse them while a delayed
    /// GPU writer may still be running.
    pub(crate) fn quarantine_file_landing(
        &self,
        claimed: &[(usize, usize, super::staging::Staged)],
    ) {
        if claimed.is_empty() {
            return;
        }
        let dests: Vec<super::transport::DestSlot> = claimed
            .iter()
            .map(|&(group, slot, _)| super::transport::DestSlot { group, slot })
            .collect();
        self.transport.quarantine_slots(&dests);
        self.watcher.defer_file_landing_slots(claimed);
    }

    /// Atomically capture a coherent `Record::Held` placement snapshot AND its
    /// [`StepSnapshotPin`] under a single residency lock hold.
    pub(crate) fn snapshot_and_pin_for_step(
        &self,
        requests: &[(usize, usize)],
        candidates: impl Iterator<Item = (usize, WeightScope, usize)>,
    ) -> Result<(
        super::directory::BankPlacementSnapshot,
        super::transport::StepSnapshotPin,
        Vec<usize>,
    ), String> {
        let independent = self.plan.backend() == seismic::BackendName::Cuda && self.plan.tier_copy_dma();
        let candidates = independent.then_some(candidates).into_iter().flatten()
            .map(|(signal, scope, choices)| {
                (signal, self.streamed_layer(scope).expect("a registered tier placement"), choices)
            });
        let (snapshot, pin, demand) = self.watcher.snapshot_and_pin_for_step(self.plan.tiered(), requests, candidates)?;
        if let Some(mirror) = &self.mirror {
            if let Err(error) = mirror.sync() {
                pin.release();
                return Err(error);
            }
        }
        Ok((snapshot, pin, demand))
    }

    /// Configure static Expert-Parallelism ownership `[start, end)` on every
    /// target streamed layer (`!layer.draft`) so `streaming_resolve` serves only
    /// `[start, end)` on this rank, or clear masking (`None`) for unsharded `P = 1`.
    pub(crate) fn configure_owned_experts(&self, owned: Option<(u64, u64)>) -> Result<(), String> {
        self.watcher.configure_owned_experts(owned)
    }

    /// Latest measured per-layer [`magnitude_cost_model::ExpertLines`] for this
    /// bank, if pricing has completed.
    pub(crate) fn priced_lines(
        &self,
    ) -> Option<std::sync::Arc<[magnitude_cost_model::ExpertLines]>> {
        self.watcher.shared().priced()
    }

    /// Retire per-request token history and pass counters in this bank's
    /// watcher when a logical request/sequence is closed.
    pub(crate) fn closed(&self, request: crate::operation::RequestId) {
        self.watcher.shared().closed(request);
    }

    /// Commit an ephemeral transactional working request's per-request watcher
    /// history into the caller's logical request ID.
    pub(crate) fn commit_request(
        &self,
        from: crate::operation::RequestId,
        into: crate::operation::RequestId,
    ) {
        self.watcher.shared().merge_request(from, into);
    }

    /// Each bank group's device convert takes its `lines` from now on
    /// (`assessment::ConvertCosts`, which the job measured): where the bank
    /// places, what a request's landing adds past its last read.
    pub fn device_convert(&self, lines: &[magnitude_cost_model::RecordLine]) {
        self.watcher.shared().device_convert(lines);
    }

    /// Install the measured launch grid and prices for tier copies together.
    pub(crate) fn apply_tier_copy(&self, costs: &crate::assessment::TierCopyCosts) -> Result<(), seismic::TensorError> {
        // The grid first: a copy is priced only by the blocks the device
        // launches it with.
        self.tier_copy_blocks(costs.blocks)?;
        let shared = self.watcher.shared();
        shared.price_copy(costs);
        Ok(())
    }

    /// Install measured per-layer expert lines, pass timings, and launch prices
    /// into this bank. Single owner shared by `ServedBank` (`P = 1`) and
    /// `ShardedMeshExecutor` (`P >= 2`).
    pub(crate) fn apply_price(
        &self,
        lines: Option<std::sync::Arc<[magnitude_cost_model::ExpertLines]>>,
        pass: Option<magnitude_cost_model::ExpertPass>,
        prices: Option<magnitude_cost_model::LaunchPrices>,
    ) {
        let shared = self.watcher.shared();
        shared.price(lines, pass, prices);
    }

    /// Apply a complete [`crate::LoadMeasures`] snapshot (`tier_copy`, `price`,
    /// `device_convert`) to this bank.
    pub fn apply_measures(&self, measures: &crate::LoadMeasures) -> Result<(), String> {
        let Some(experts) = measures.experts.as_ref() else {
            return Ok(());
        };
        tracing::info!(
            read = experts.read.why().as_deref().unwrap_or("measured"),
            lines = experts.lines.why().as_deref().unwrap_or("measured"),
            pass = experts.pass.why().as_deref().unwrap_or("measured"),
            tier_copy = experts.tier_copy.why().as_deref().unwrap_or("measured"),
            convert = experts.convert.why().as_deref().unwrap_or("measured"),
            "the experts are priced"
        );
        if let Some(Some(costs)) = experts.tier_copy.measured() {
            self.apply_tier_copy(costs)
                .map_err(|error| format!("a list grid's blocks: {error}"))?;
        }
        let prices = measures.costs.as_ref().ok().map(|costs| costs.prices.clone());
        self.apply_price(
            experts.lines.measured().cloned(),
            experts.pass.measured().cloned(),
            prices,
        );
        if let Some(Some(lines)) = experts.convert.measured() {
            self.device_convert(lines);
        }
        Ok(())
    }

    /// Notify this bank's watcher that a drafter pass is running for
    /// approximately `estimated_seconds`, opening idle carryover prefetching.
    pub(crate) fn draft_window(&self, estimated_seconds: f64) {
        self.watcher.shared().draft_window(estimated_seconds);
    }

    /// Notify this bank's watcher of drafted/anchor tokens for `request` so
    /// token-conditioned cross-burst foresight prefetches ahead of verify.
    pub(crate) fn draft_tokens(
        &self,
        request: crate::operation::RequestId,
        tokens: &[crate::operation::TokenId],
    ) {
        self.watcher.shared().draft_tokens(request, tokens.to_vec());
    }

    /// Each streamed layer's host lines as the load measured them: what the
    /// load's misses are priced along, with the GPU's.
    pub fn lines(&self) -> std::sync::Arc<[crate::assessment::BankLines]> {
        self.lines.clone()
    }

    /// The slots each layer commits now.
    pub fn slots(&self) -> u64 {
        self.commitment().slots.load(Ordering::Acquire)
    }

    /// The host slots the bank's host tier commits now, and the most it
    /// holds; none without a tier.
    pub fn host_tier(&self) -> Option<(u64, u64)> {
        self.host.as_ref().map(|host| {
            let tier = host.lock().expect("host tier");
            (tier.commitment.slots.load(Ordering::Acquire), tier.ceiling)
        })
    }

    /// The host slots the bank holds now: its host tier's, and none of a
    /// bank without a tier.
    pub fn host_slots(&self) -> u64 {
        self.host_tier().map_or(0, |(slots, _)| slots)
    }

    /// Record `resize` as the last of `slots`, its experts' or its host
    /// tier's ([`ElasticBank::record_resize`]).
    pub fn record_resize(&self, slots: BankSlots, resize: BankResize) {
        match slots {
            BankSlots::Experts => *self.last_resize.lock().expect("the experts' last resize") = Some(resize),
            BankSlots::Host => {
                let tier = self.host.as_ref().expect("a host tier's resize is of a bank with one");
                tier.lock().expect("host tier").last_resize = Some(resize);
            }
        }
    }

    /// [`ElasticBank::residency`]: the slots committed now, and the records'
    /// charge in each store: the granules their pool's store charges the
    /// bank's records (`Stores::charged`), and the lent records' allocations
    /// as Seismic measures them.
    fn residency(&self) -> Result<ExpertResidency, DomainError> {
        let slots = self.slots();
        let topology = self.device.topology();
        let identity = |store| {
            topology
                .store_identity(store)
                .ok_or_else(|| DomainError::invariant("a charged store belongs to the topology"))
        };
        let mut stores = std::collections::BTreeMap::<(bool, seismic::StoreIdentity), u64>::new();
        let mut charge = |identity: seismic::StoreIdentity, bytes: u64| {
            *stores.entry((identity == seismic::StoreIdentity::HostRam, identity)).or_default() += bytes;
        };
        let pooled = |tier: BankTier| {
            let contract = match tier {
                BankTier::Bank => self.plan.bank_contract(),
                BankTier::Host => self.plan.lent_contract(tier),
            };
            topology
                .first_store(self.device.info(), contract)
                .ok_or_else(|| DomainError::invariant(format!("the {tier:?} pool's contract places in no store")))
                .and_then(identity)
        };
        let overflow = self.watcher.shared().overflow();
        let overflow_bytes = overflow.bytes_held();
        charge(pooled(BankTier::Bank)?, self.charged());
        if self.host.is_some() {
            charge(pooled(BankTier::Host)?, self.host_charged().saturating_add(overflow_bytes));
        }
        for tensor in self.layout.lent.iter().flat_map(|lent| lent.iter().map(|(_, tensor)| tensor)) {
            let charges = tensor
                .observe_storage()
                .store_charges()
                .ok_or_else(|| DomainError::invariant("a held allocation is charged"))?;
            for (store, bytes) in charges {
                charge(identity(store)?, bytes);
            }
        }
        // Each physical stack's experts the bank holds and those its host tier
        // or pageable `HostOverflow` holds alone (strictly disjoint:
        // `VRAM ⊥ HostTier ⊥ HostOverflow`): the rest only the file holds.
        // Count each physical stack once.
        let (held, alone) = self.watcher.shared().holdings();
        let mut disk_bytes = 0u64;
        for (stack, &rep) in self.plan.layers().stack_representatives().iter().enumerate() {
            let layer = &self.plan.layers()[rep];
            let resident = (held[rep] as u64)
                .saturating_add(alone[rep] as u64)
                .saturating_add(overflow.held_in_layer(stack) as u64);
            disk_bytes += layer.experts.saturating_sub(resident) * self.stored_bytes_of(layer.group)?;
        }
        Ok(ExpertResidency {
            experts: self.plan.widest(),
            slots: self.plan.target_vram_slots(slots),
            floor: self.plan.target_vram_slots(self.counts.floor()),
            ceiling: self.plan.target_vram_slots(self.plan.ceiling),
            stores: stores.into_iter().map(|((_, store), bytes)| (store, bytes)).collect(),
            disk_bytes,
            // A tier at its slots, up to its ceiling.
            host: self
                .host
                .as_ref()
                .map(|tier| {
                    let tier = tier.lock().expect("host tier");
                    let slots = tier.commitment.slots.load(Ordering::Acquire);
                    HostResidency {
                        slots,
                        ceiling: tier.ceiling,
                        bytes: tier.stores.charged().saturating_add(overflow_bytes),
                        backing: tier.commitment.backing_running(),
                        last_resize: tier.last_resize,
                    }
                }),
            cover: self.watcher.shared().cover(),
            // The tables are the served bank's (`ServedBank::residency`).
            tables: Vec::new(),
            last_resize: *self.last_resize.lock().expect("the experts' last resize"),
        })
    }

    /// The bytes the model file stores one expert of group `group` in,
    /// summed over its record's routed tensors.
    fn stored_bytes_of(&self, group: usize) -> Result<u64, DomainError> {
        self.plan.groups()[group]
            .record
            .iter()
            .try_fold(0u64, |sum, (_, tensor)| Ok::<_, String>(sum + tensor.stored_bytes()?))
            .map_err(DomainError::invariant)
    }

    /// Count a direct-bank decode from its actual pinned projection.
    #[cfg(test)]
    pub(crate) fn note_direct_decode(&self) {
        self.resident_decodes.fetch_add(1, Ordering::Relaxed);
    }

    /// Decode steps for which every target expert was directly addressable.
    #[cfg(test)]
    pub(crate) fn resident_decodes(&self) -> u64 {
        self.resident_decodes.load(Ordering::Relaxed)
    }

    /// The steps a prompt group runs while decode waits, at most `capacity`
    /// (`Shared::group_size`).
    pub fn group_size(&self, capacity: usize) -> usize {
        self.watcher.shared().group_size(capacity)
    }

    /// The streamed layer of `scope`: its index and its group.
    fn layer(&self, scope: WeightScope) -> Result<(usize, usize), String> {
        self.plan
            .layer(scope)
            .map(|(index, layer)| (index, layer.group))
            .ok_or_else(|| format!("{scope:?} is not a streamed routed layer"))
    }

    /// Whether `role` is a banked expert stack.
    pub fn holds(&self, role: WeightRole) -> bool {
        RoutedTensor::of(role.kind).is_some() && self.plan.layer(role.scope).is_some()
    }

    /// The group tensor a banked expert stack of `role` is bound as.
    pub fn records(&self, role: WeightRole) -> Result<&Tensor, String> {
        let kind = RoutedTensor::of(role.kind).ok_or_else(|| format!("{role:?} is no routed tensor of a record"))?;
        self.layout.groups[self.layer(role.scope)?.1]
            .records
            .get(kind)
            .ok_or_else(|| format!("{role:?} is no routed tensor of its layer's record"))
    }

    /// The home records of a banked expert stack of `role` (`Self::homes`),
    /// of a bank planned whole.
    pub fn home(&self, role: WeightRole) -> Result<&Tensor, String> {
        let kind = RoutedTensor::of(role.kind).ok_or_else(|| format!("{role:?} is no routed tensor of a record"))?;
        self.homes
            .as_ref()
            .ok_or_else(|| format!("{role:?}'s bank is never whole and has no home records"))?[self.layer(role.scope)?.0]
            .get(kind)
            .ok_or_else(|| format!("{role:?} is no routed tensor of its layer's record"))
    }

    /// Only permanent home records may be held in the compiled weights.
    pub(crate) fn is_resident_whole(&self) -> bool {
        self.plan.fixed_homes() && self.homes.is_some()
    }

    /// Return `(role, values, optional_expert_scale)` for every target-layer
    /// routed expert tensor held in this bank's home records.
    ///
    /// Streamed steps bind records and their pinned placement together
    /// at dispatch. Only fully resident weights can be held statically.
    pub(crate) fn resident_target_weights(
        &self,
    ) -> Result<Vec<(WeightRole, Tensor, Option<Tensor>)>, String> {
        if self.is_resident_whole() {
            let mut out = Vec::new();
            for layer in self.plan.layers() {
                if layer.is_draft() {
                    continue;
                }
                for (kind, _) in layer.resident.iter() {
                    let role = WeightRole {
                        scope: layer.scope,
                        kind: kind.kind(),
                    };
                    let values = self.home(role)?.clone();
                    let scale = self.expert_scale(role).ok().cloned();
                    out.push((role, values, scale));
                }
            }
            return Ok(out);
        }
        if self.plan.fixed_homes() {
            return Err(
                "resident expert bank is missing home records for TargetProgram".into(),
            );
        }
        for layer in self.plan.layers() {
            if layer.is_draft() {
                continue;
            }
            for (kind, _) in layer.resident.iter() {
                let role = WeightRole {
                    scope: layer.scope,
                    kind: kind.kind(),
                };
                let _ = self.records(role)?;
            }
        }
        Ok(Vec::new())
    }

    /// The per-expert second-level scale of a banked expert stack of
    /// `role`.
    pub fn expert_scale(&self, role: WeightRole) -> Result<&Tensor, String> {
        let kind = RoutedTensor::of(role.kind).ok_or_else(|| format!("{role:?} is no routed tensor of a record"))?;
        let index = self.layer(role.scope)?.0;
        let rep = self.plan.stack_representative(self.plan.stack_of(index));
        self.layout.layers[rep]
            .expert_scales
            .get(kind)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("{role:?} has no second-level scale"))
    }

    /// Step `sequence`'s run of streamed layer `layer`'s block was sampled
    /// (`spans`, `marks` at its ends), whose device time its completion
    /// observes into the layer's block line.
    pub(crate) fn block_sampled(&self, sequence: u64, layer: usize, submission: &seismic::TracedSubmission) {
        self.watcher.shared().block_sampled(sequence, layer, submission);
    }

    /// The bank's index of the streamed routed layer of `scope`.
    pub(crate) fn streamed_layer(&self, scope: WeightScope) -> Result<usize, String> {
        self.layer(scope).map(|(index, _)| index)
    }

    /// Recurrent visits can share one physical stack. Placements are indexed
    /// by that stack, while CPU site policy and reported routes are per visit.
    pub(crate) fn streamed_stack(&self, scope: WeightScope) -> Result<usize, String> {
        self.streamed_layer(scope).map(|visit| self.plan.stack_of(visit))
    }

    /// The physical records of a host tier for a single weight plane.
    pub(crate) fn tier_tensor(&self, scope: WeightScope, kind: RoutedTensor) -> Result<&Tensor, String> {
        let (_, group) = self.layer(scope)?;
        self.layout.host.as_ref()
            .and_then(|tiers| tiers[group].get(kind))
            .ok_or_else(|| format!("bank has no host tier for {kind:?} in {scope:?}"))
    }

    pub(crate) fn site_policy(&self, scope: WeightScope) -> Result<&Tensor, String> {
        let layer = self.streamed_layer(scope)?;
        Ok(self.mirror.as_ref().map_or(&self.layout.layers[layer].policy, |mirror| mirror.policy_dev(layer)))
    }

    pub(crate) fn site_compute(&self) -> &crate::experts::Compute {
        &self.watcher.shared().compute
    }

    /// Visit every allocation the bank holds: its layout's but its records,
    /// which are views of their pool's granules (`Self::charged`), the
    /// floor's placed words and a group's more places'.
    pub fn visit_storage(&self, visit: &mut dyn FnMut(&Tensor)) {
        self.layout
            .owned()
            .into_iter()
            .filter(|(part, _)| !matches!(*part, "group: records" | "host tier"))
            .map(|(_, tensor)| tensor)
            .chain(self.floor.iter())
            .for_each(&mut *visit);
        if let Some(held) = self.held.lock().expect("held places").as_ref() {
            held.iter().for_each(&mut *visit);
        }
        if let Some(mirror) = &self.mirror {
            mirror.visit_storage(visit);
        }
    }

    /// The storage a group of `places` chain places holds of the bank beside
    /// the floor's (`Self::hold_places`): none of one place, which the
    /// floor's words serve.
    pub fn placed_demand(&self, places: std::num::NonZeroU64) -> Result<crate::memory::ClaimDemand, String> {
        match places.get() {
            1 => Ok(Default::default()),
            _ => self.plan.placed_demand(places),
        }
    }

    /// The placed parts' words of a group of `places` chain places, held
    /// once installed (`Self::hold_places`): none of one place, which the
    /// floor's serve. Why the device could not hold them, which leaves
    /// what is held now.
    pub fn place(&self, charges: &seismic::Charges, places: std::num::NonZeroU64) -> Result<Places, crate::resources::AllocationError> {
        Ok(Places(match places.get() {
            1 => None,
            _ => Some(allocate_placed(charges, &self.plan, places)?),
        }))
    }

    /// Hold `places` (`Self::place`) for every step from now, between
    /// flights, returning the previously held `Places` without dropping them
    /// so the caller can release pinned host backing off the scheduler thread.
    pub fn take_places(&self, places: Places) -> Result<Places, String> {
        let words = placed_words(&self.plan, places.0.as_ref().unwrap_or(&self.floor))?;
        self.watcher.shared().place(words)?;
        let prev = std::mem::replace(&mut *self.held.lock().expect("held places"), places.0);
        Ok(Places(prev))
    }

    /// Hold `places` (`Self::place`) for every step from now, between
    /// flights: the watcher serves each place's scratch requests, and the
    /// telemetry reads each record's group reads, from their words.
    pub fn hold_places(&self, places: Places) -> Result<(), String> {
        drop(self.take_places(places)?);
        Ok(())
    }

    /// Every byte the bank is charged: its records' granules in each pool,
    /// and every other allocation's bytes. Off the domain's thread its
    /// charge rises only under [`Self::hold_rises`], which the domain holds
    /// while it observes Seismic's charge and classifies the bank against
    /// it, so one reading and its classification are of one state; a
    /// release off the thread only ever lowers it.
    pub fn storage_bytes(&self) -> Result<u64, &'static str> {
        let mut bytes = self.charged().checked_add(self.host_charged());
        self.visit_storage(&mut |tensor| {
            let charged = tensor.observe_storage().charged_bytes().expect("a held allocation is charged");
            bytes = bytes.and_then(|bytes| bytes.checked_add(charged));
        });
        bytes.ok_or("the expert bank's charge overflows")
    }

    /// Hold every rise of the bank's charge off the domain's thread (a
    /// growth's claims on its resize thread, `resize::grow_by_slots`) until the
    /// guard drops: what the domain holds across one observation of
    /// Seismic's charge and the classification read against it.
    pub fn hold_rises(&self) -> std::sync::MutexGuard<'_, ()> {
        self.stores.rise_gate().hold_priority(&self.rises)
    }

    /// What streamed layer `layer`'s CPU site answered of step `step`
    /// (`Compute::answered`).
    #[cfg(test)]
    pub(crate) fn site_answered(&self, layer: usize, step: u64) -> Option<crate::experts::Answered> {
        self.watcher.shared().site_answered(layer, step)
    }

    /// What bank-served and scratch-served steps cost each streamed layer
    /// so far, in decoder order, and the last step completed.
    pub fn costs(&self) -> ExpertCosts {
        self.watcher.shared().costs()
    }

    /// The experts each streamed layer holds, ascending, as its slot map
    /// names them.
    pub fn held(&self) -> Vec<Vec<usize>> {
        self.watcher.shared().held()
    }

    /// Each group's lend and decode capacity (`Shared::lend`).
    pub fn lend(&self) -> Vec<GroupLend> {
        self.watcher.shared().lend()
    }

    /// What a load recording its routes recorded since last taken; none of
    /// a load that records none (`Shared::take_routes`).
    pub fn take_routes(&self) -> Option<RecordedRoutes> {
        self.watcher.shared().take_routes()
    }
}

/// The granule pool a fixture's slab stores of `regions` (`rows_per_slab`
/// rows a slab over `logical_rows`) lie in: one of the store `contract`
/// places in on `charges`' device, in blocks of `block_granules` granules,
/// charged to their entry of that store: the claim a qualification or a
/// measurement allocates under. Each is a pool of its own, beside the
/// device's others.
///
/// # Panics
/// Through charges that allocate nothing ([`seismic::Charges::none`]): a
/// pool's blocks are bytes, which such charges never allocate.
pub(crate) fn fixture_pool(
    charges: &seismic::Charges,
    contract: seismic::Contract,
    rows_per_slab: u64,
    logical_rows: u64,
    regions: &[seismic::SlabRegion],
    block_granules: u64,
) -> Result<seismic::Pool, seismic::TensorError> {
    let slab = seismic::SlabLayout::for_regions(rows_per_slab, logical_rows, regions)?;
    let granule = slab.slab_bytes.next_multiple_of(slab.slab_alignment);
    seismic::Pool::open(&seismic::PoolCharges::one(charges), contract, granule, block_granules.max(1) * granule)
}

/// A slab store of `regions` in a fixture's pool ([`fixture_pool`]), every
/// slot free.
pub(crate) fn pooled_slabs(
    charges: &seismic::Charges,
    contract: seismic::Contract,
    rows_per_slab: u64,
    logical_rows: u64,
    regions: &[seismic::SlabRegion],
    block_granules: u64,
) -> Result<seismic::SlabTensor, seismic::TensorError> {
    let pool = fixture_pool(charges, contract, rows_per_slab, logical_rows, regions, block_granules)?;
    seismic::SlabTensor::in_pool(charges, &pool, rows_per_slab, logical_rows, regions)
}

/// A fixture's records as a load's bank holds a group's: a slab store of a
/// record a slab in a granule pool of its own, of the store `contract`
/// places in on `device`, charged to a tally of that store
/// (`seismic::memory::Tally`). What a fixture binds where a load binds a
/// bank's records (a qualification's, a measurement's).
pub(crate) struct PooledRecords {
    /// Its region, which kernels bind as the bank's records.
    pub records: Tensor,
    /// Each held record's view, which the host writes and reads.
    pub views: Vec<Tensor>,
    /// The store, whose granules the views lie in, held while they are.
    _store: seismic::SlabTensor,
}

/// `records` records of `element` rows of `row_shape`, the first `held`
/// claimed ([`PooledRecords`]).
pub(crate) fn pooled_records(
    charges: &seismic::Charges,
    contract: seismic::Contract,
    element: seismic::Element,
    row_shape: &[u64],
    records: u64,
    held: u64,
) -> Result<PooledRecords, seismic::TensorError> {
    let regions = [seismic::SlabRegion { element, row_shape: row_shape.to_vec() }];
    let store = pooled_slabs(charges, contract, 1, records, &regions, held)?;
    let views = (0..held)
        .map(|_| {
            let record = store.add_slab(seismic::SlabFill::Zeroed)?;
            store
                .slab_region(record, 0)?
                .ok_or_else(|| seismic::TensorError::SlabLayout("a claimed record has a region".into()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(PooledRecords { records: store.logical_region(0)?, views, _store: store })
}

/// Instance `place` of placed part `part` of `layer` of its allocation
/// `tensor`: its planned words, from the instance's start at the part's
/// stride (`ExpertBankPlan::place_stride`, whole u64s). The one slicing of a
/// placed part, the bank's binding and the watcher's.
fn place_words(plan: &ExpertBankPlan, layer: usize, part: BankPart, tensor: &Tensor, place: u64) -> Result<Tensor, String> {
    let words = plan.part_shape(layer, part)?.1[0];
    let start = plan.place_stride(layer, part)? * place;
    tensor
        .slice_leading(start, start + words)
        .map_err(|error| format!("chain place {place} of bank part {part:?}: {error}"))
}

/// The placed parts' words of a group's places (`ExpertBank::place`), the
/// floor's where none: what `ExpertBank::hold_places` holds.
pub(crate) struct Places(Option<PlacedAllocations<Tensor>>);

impl Places {
    /// The floor's one place, whose words the bank always holds: nothing
    /// allocated.
    pub(crate) fn floor() -> Self {
        Self(None)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

/// The placed parts' words of `places` chain places on `device`, zeroed,
/// host-shared (`ExpertBankPlan::placed`).
fn allocate_placed(
    charges: &seismic::Charges,
    plan: &ExpertBankPlan,
    places: std::num::NonZeroU64,
) -> Result<PlacedAllocations<Tensor>, crate::resources::AllocationError> {
    let planned = plan.placed(places).map_err(|detail| {
        crate::resources::AllocationError::Plan(crate::error::InvariantError { context: "expert bank places", detail })
    })?;
    planned.try_map(|(element, extents)| {
        Tensor::words(charges, *element, extents).map_err(crate::resources::AllocationError::Tensor)
    })
}

/// The watcher's words of `placed`: each place's scratch flags
/// (`place_words`), and each streamed layer's group reads at their stride,
/// every word zero.
fn placed_words(plan: &ExpertBankPlan, placed: &PlacedAllocations<Tensor>) -> Result<PlacedWords, String> {
    let words = |tensor: &Tensor| Words::new(tensor.clone(), tensor.byte_len() / 4, 0);
    let each = |layer: usize, part: BankPart, tensor: &Tensor| {
        (0..placed.places)
            .map(|place| words(&place_words(plan, layer, part, tensor, place)?))
            .collect::<Result<Vec<_>, String>>()
    };
    Ok(PlacedWords {
        // The load's flags, of one shape at every layer.
        flags: each(0, BankPart::ScratchFlags, &placed.flags)?,
        layers: placed
            .layers
            .iter()
            .enumerate()
            .map(|(layer, words_of)| {
                Ok(PlacedLayerWords {
                    group_reads: words(&words_of.group_reads)?,
                    stride: usize::try_from(plan.place_stride(layer, BankPart::GroupReads)?)
                        .map_err(|_| "group reads exceed the host")?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?,
    })
}

/// Each layer's slot map, its view of its group's map: its experts from the
/// map word of its expert 0 (`ExpertBankPlan::home`).
fn slot_maps(plan: &ExpertBankPlan, layout: &BankLayout<Tensor>) -> Result<Vec<Tensor>, String> {
    plan.layers()
        .iter()
        .enumerate()
        .map(|(index, layer)| {
            let home = plan.home(index);
            layout.groups[layer.group]
                .map
                .slice_leading(home, home + layer.experts)
                .map_err(|error| format!("a layer's slot map view failed: {error}"))
        })
        .collect()
}

/// Each layer's home records of each routed tensor (`ExpertBank::homes`):
/// its group's records' region's view of its experts from its home record
/// (`ExpertBankPlan::home`), as its slot map is its map's.
fn homes(plan: &ExpertBankPlan, layout: &BankLayout<Tensor>) -> Result<Vec<RecordTensors<Tensor>>, String> {
    plan.layers()
        .iter()
        .enumerate()
        .map(|(index, layer)| {
            let home = plan.home(index);
            layout.groups[layer.group].records.as_ref().try_map(|_, records| {
                records
                    .slice_leading(home, home + layer.experts)
                    .map_err(|error| format!("a layer's home records view failed: {error}"))
            })
        })
        .collect()
}

#[cfg(test)]
mod tests;
