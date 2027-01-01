//! The single memory budget owner for static catalog assessment, device-free
//! load preview, and opened-device planning / loading, together with the
//! load's once-decided [`PlanForm`].
//!
//! Every fit, room, and host-left calculation goes exclusively through
//! [`AssessmentMemoryCharge::store_demands`] against one [`MemoryBudget`]:
//! - [`MemoryBudget::stable`]: structural capacity (`available == capacity`),
//!   used only by cached static catalog assessment.
//! - [`MemoryBudget::live_status`]: live headroom from a `seismic::Status`
//!   snapshot (`FitMode::Live`), used by device-free load preview.
//! - [`MemoryBudget::live_ledger`]: live headroom from an opened device's
//!   settled `DeviceReading` and `DeviceLedgers` (`room_after` + `held`), used
//!   by opened-device Prepare and Load.
//! - [`MemoryBudget::fixed`]: synthetic budget for unit tests.

use super::{AssessmentFit, AssessmentFitVerdict, AssessmentMemoryCharge, ExecutionPlanDraft, PlannedDevice, StoreDemands};
use crate::assessment::DomainFit;
use crate::memory::headroom::{
    discrete_host_aperture, discrete_host_aperture_static, static_os_ram_usable,
    streamable_resident_cushion, StoreHeadroomInput, StoreReservePolicy,
};
use crate::memory::ledger::{DeviceLedgers, DeviceReading};
use crate::platform::{DomainRole, Fit, FitMode, SelectedDevice, is_unified_host};
use crate::PlanError;
use seismic::{Contract, DeviceTopology, Executor, Status, StoreId};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU64;

/// Whether a load holds its model's experts whole-resident or streams them
/// through an expert bank.
///
/// Decided once at load preview against [`MemoryBudget::live_status`], stamped
/// onto `ExecutionManifest`, included in `prepared_key`, and honored without
/// toggling across Prepare and Load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanForm {
    /// Experts held whole (either in a whole bank or as resident weights).
    Whole,
    /// Experts streamed through an expert bank sized to live memory.
    Streamed,
}

/// Memory budget for one physical store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreBudget {
    /// Store identity in the topology (`None` only for synthetic
    /// [`MemoryBudget::fixed`] budgets).
    pub store: Option<StoreId>,
    pub role: DomainRole,
    pub capacity: u64,
    pub available: u64,
}

/// A whole plan's fit against a [`MemoryBudget`]: the device allocation
/// store's available room, what the plan requires there, and how far the plan
/// is short and in which store role (with that limiting store's exact
/// `required` and `available`), if it does not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WholeFit {
    /// Device allocation store available room.
    pub available: u64,
    /// Device allocation store bytes required by the plan.
    pub needed: u64,
    /// Deficit in the limiting store, or `None` when the plan fits.
    pub short: Option<NonZeroU64>,
    /// Role of the limiting store when `short` is `Some`.
    pub limiting: Option<DomainRole>,
    /// Required bytes in the limiting store (or device store when fitting).
    pub limiting_required: u64,
    /// Available bytes in the limiting store (or device store when fitting).
    pub limiting_available: u64,
    /// Whether `short` was caused by a single allocation exceeding
    /// `max_allocation_bytes` rather than total store capacity/room.
    pub single_allocation_short: bool,
}

/// The single memory budget owner shared by static assessment, device-free
/// load preview, and opened-device planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBudget {
    /// The executor's device allocation store. On unified memory (Metal, CPU),
    /// host RAM is this store and `host` is `None`.
    pub device: StoreBudget,
    /// Separate host RAM store on split (discrete GPU) topologies; `None` on
    /// unified memory.
    pub host: Option<StoreBudget>,
    /// Static usable ceiling of a discrete GPU's driver-capped host-RAM
    /// aperture (`discrete_host_aperture_static`), when present. Preserved so
    /// [`Self::partition_for_mesh`] applies `P`-way WDDM shared-aperture
    /// accounting without over-clamping user-capped `HostRam` (#714).
    host_aperture_static: Option<u64>,
    /// Live usable ceiling of a discrete GPU's driver-capped host-RAM aperture
    /// (`discrete_host_aperture` / `reading.host_aperture_room()`), when
    /// present.
    host_aperture_live: Option<u64>,
    /// Physical host RAM budget on unified Metal where `device` is bounded by
    /// the wired GPU working-set ceiling (`HostGrant::Wired`). Enforces
    /// `device + host <= unified_host_ram` beside `device <= self.device` so
    /// unwired Rust host heap (`host_bytes`) is charged against host RAM
    /// supply rather than Metal's wired ceiling.
    pub unified_host_ram: Option<StoreBudget>,
    /// OS-managed host RAM budget on asymmetric BIOS-split unwired unified GPUs
    /// (`dedicated > 0`, e.g. Windows Strix Halo 96 GiB BIOS VRAM + 32 GiB
    /// OS RAM) where host-only allocations (`host_bytes`: Rust runtime,
    /// vocabulary, compiled pipelines, sealed/bound graphs, `HostTable`)
    /// cannot reside in BIOS-dedicated VRAM. Enforces
    /// `host <= unified_os_ram` beside `device + host <= self.device`.
    pub unified_os_ram: Option<StoreBudget>,
    /// Live immediate-supply wired headroom (`immediate_supply - pinned_reserve`,
    /// excluding `cold_reclaimable`) on unified Metal (`HostGrant::Wired`).
    /// Used by [`Self::for_streamable_whole`] so a streamable MoE never locks
    /// all experts permanently into wired RAM by spending other apps'
    /// compressed/swapped pages (`cold_reclaimable`) when it can stream cleanly
    /// within immediate supply. `None` on static budgets and non-wired stores.
    wired_immediate_available: Option<u64>,
    /// Elastic-bank device ceiling (`bank_budget()` / `import_room()` on live
    /// ledgers, or `DiscreteCacheReservePolicy::safe_occupancy` on static and
    /// device-free live status budgets) for discrete GPUs whose elastic bank
    /// reserve sits below full resident `device.available` (Windows WDDM
    /// `WddmLocal` and non-WDDM discrete CUDA/Vulkan `Fixed`). Used by
    /// [`Self::for_elastic_bank`] so `settle_bank_at` and
    /// `fit_bank_slots_at_paths` bound elastic slots above the bank floor
    /// without restricting resident or bank-floor admissibility.
    bank_device_available: Option<u64>,
    /// Worker process's already-resident untracked host footprint
    /// (`phys_footprint - ledger_allocated`) at the reading, bounded per
    /// charge to the subset of `host_process` that can already be resident
    /// (`runtime + vocabulary`, plus `programs` once [`Self::programs_prepared`])
    /// so post-open allocations (`programs`, sealed/bound graphs, host tables)
    /// are never erased and phantom headroom is never fabricated.
    own_host_credit: u64,
    /// Whether `prepare_programs` has already loaded native kernels into this
    /// process, allowing [`Self::own_host_credit`] to overlap with
    /// `HostProcessBytes::programs`.
    programs_prepared: bool,
    /// Whether `place_whole_resident` and `load_confirm` (for non-banked plans)
    /// may fall back to startup-only resident admission when live headroom sits
    /// below structural capacity and the full workload fits structural capacity:
    /// true on OS-reclaimable unified RAM (macOS Metal `WiredUnified`, CPU-only
    /// `Host`) and single-device discrete GPUs (`Fixed` and `WddmLocal`), where
    /// dense models' elastic KV history and lazy optional components grow on
    /// demand under device-ledger admission (and on `WddmLocal`, `fit_startup`
    /// already enforces `DXGI.Budget - wddm_local_resident_reserve` so startup
    /// never spills into Shared GPU Memory, #1031, #1054). False on
    /// driver-grant-capped unwired unified APUs (Linux `amdgpu` TTM / Windows
    /// WDDM `UnwiredUnified`, #612), multi-GPU sharded meshes, and
    /// [`Self::for_streamable_resident`].
    allows_startup_fallback: bool,
    /// OS active reclaim band (`HostSample::reclaim_band`, `0` on discrete VRAM
    /// and synthetic fixed budgets) used by [`Self::for_streamable_resident`] to
    /// derive the inelastic operating cushion alongside store `capacity`.
    reclaim_band: u64,
    /// Maximum size of a single device allocation (`executor.limits().max_allocation`).
    /// Every single allocation (workspace arena, prefill arena, weight tensor,
    /// state slab, graph slot buffer, upload staging) must fit within this ceiling.
    pub max_allocation_bytes: u64,
}

impl MemoryBudget {
    /// Static capacity budget (`FitMode::Stable`, `available == capacity`).
    ///
    /// Used only by cached static catalog assessment.
    pub fn stable(
        topology: &DeviceTopology,
        executor: &Executor,
        status: &Status,
    ) -> Result<Self, PlanError> {
        Self::from_fit(topology, executor, status, FitMode::Stable)
    }

    /// Static capacity budget for a planned device at its selection reading.
    pub fn of_stable(device: &PlannedDevice) -> Result<Self, PlanError> {
        Self::stable(device.topology(), device.executor(), device.status())
    }

    /// Static capacity budget for a selected device at its selection reading.
    pub fn of_selected_stable(selected: &SelectedDevice) -> Result<Self, PlanError> {
        Self::stable(&selected.reading.topology, &selected.info, &selected.reading.status)
    }

    /// Live headroom budget from a device-free `Status` snapshot
    /// (`FitMode::Live`: `host.supply.total()` bounded by `grant_left`).
    ///
    /// Used by device-free Load Preview.
    pub fn live_status(
        topology: &DeviceTopology,
        executor: &Executor,
        status: &Status,
    ) -> Result<Self, PlanError> {
        Self::from_fit(topology, executor, status, FitMode::Live)
    }

    /// Live headroom budget for a selected device at its selection reading.
    pub fn of_selected_live(selected: &SelectedDevice) -> Result<Self, PlanError> {
        Self::live_status(&selected.reading.topology, &selected.info, &selected.reading.status)
    }

    /// Live headroom budget from an opened device's settled `DeviceReading`
    /// and `DeviceLedgers`: `reading.room_after(ledgers).device.room() + held`
    /// (and host room on split GPUs).
    ///
    /// `held` is device bytes the load already holds that the charges it prices
    /// count too (e.g. `AttestedPrograms::DEVICE_BYTES` during `finalize_readout`).
    pub fn live_ledger(
        topology: &DeviceTopology,
        executor: &Executor,
        reading: &DeviceReading,
        ledgers: &DeviceLedgers,
        held: u64,
    ) -> Self {
        let at = reading.room_after(ledgers);
        let host_ram = topology.host_ram().id();
        let unified_host = is_unified_host(topology, executor);
        let device_path = (!unified_host).then(|| {
            executor
                .paths(Contract::DeviceOnly)
                .first()
                .and_then(|id| topology.access_path(*id))
                .expect("invariant violated: executor has no device storage path")
        });
        let device_store = device_path.map_or(host_ram, |path| path.store());
        let device_available = if at.device.is_unwired_unified_host() {
            at.device.unwired_uma_settlement_room().saturating_add(held)
        } else if at.device.is_wddm_local() {
            at.device.wddm_resident_room().saturating_add(held)
        } else {
            at.device.room().saturating_add(held)
        };
        let device_capacity = match device_path.and_then(|path| path.grant()) {
            Some(grant) => at.device.capacity().min(grant.bytes.value).max(device_available),
            None => at.device.capacity(),
        };
        let device = StoreBudget {
            store: Some(device_store),
            role: DomainRole::Allocation,
            capacity: device_capacity,
            available: device_available,
        };
        let (host, host_aperture_static, host_aperture_live) = if unified_host {
            (None, None, None)
        } else {
            let h = at
                .host
                .as_ref()
                .expect("invariant violated: split store demands require a host room reading");
            let host_static_usable = h.pinned_capacity();
            let aperture_static = discrete_host_aperture_static(topology, executor);
            let aperture_live = reading.host_aperture_room();
            let capacity = match aperture_static {
                Some(cap) => host_static_usable.min(cap),
                None => host_static_usable,
            };
            let mut available = h.pinned_room().min(capacity);
            if let Some(live_aperture) = aperture_live {
                available = available.min(live_aperture);
            }
            (
                Some(StoreBudget {
                    store: Some(host_ram),
                    role: DomainRole::Staging,
                    capacity,
                    available,
                }),
                aperture_static,
                aperture_live,
            )
        };
        let unified_host_ram = (unified_host && at.device.wired_limit().is_some()).then(|| {
            let host_available = at.device.host_room().saturating_add(held);
            StoreBudget {
                store: Some(host_ram),
                role: DomainRole::Allocation,
                capacity: at.device.host_capacity().max(host_available),
                available: host_available,
            }
        });
        let unified_os_ram = (unified_host && at.device.dedicated() > 0).then(|| {
            let os_available = at.device.os_ram_room();
            StoreBudget {
                store: Some(host_ram),
                role: DomainRole::Staging,
                capacity: at.device.os_ram_capacity().max(os_available),
                available: os_available,
            }
        });
        let wired_immediate_available = (unified_host && at.device.wired_limit().is_some())
            .then(|| at.device.pinned_room().saturating_add(held).min(device_available));
        let bank_device_available = if at.device.is_unwired_unified_host() {
            Some(device_available)
        } else if at.device.bank_budget() < at.device.budget() {
            Some(at.device.import_room().saturating_add(held).min(device_available))
        } else {
            None
        };
        let allows_startup_fallback = !at.device.is_unwired_unified_host();
        let reclaim_band = at.device.reclaim_band();
        let max_allocation_bytes = executor.limits().max_allocation.bytes();
        Self {
            device,
            host,
            host_aperture_static,
            host_aperture_live,
            unified_host_ram,
            unified_os_ram,
            wired_immediate_available,
            bank_device_available,
            own_host_credit: 0,
            programs_prepared: false,
            allows_startup_fallback,
            reclaim_band,
            max_allocation_bytes,
        }
    }

    /// Synthetic budget with fixed device (and optional host) bytes, for unit
    /// tests.
    pub fn fixed(device: u64, host: Option<u64>) -> Self {
        Self {
            device: StoreBudget {
                store: None,
                role: DomainRole::Allocation,
                capacity: device,
                available: device,
            },
            host: host.map(|bytes| StoreBudget {
                store: None,
                role: DomainRole::Staging,
                capacity: bytes,
                available: bytes,
            }),
            host_aperture_static: None,
            host_aperture_live: None,
            unified_host_ram: None,
            unified_os_ram: None,
            wired_immediate_available: None,
            bank_device_available: None,
            own_host_credit: 0,
            programs_prepared: false,
            allows_startup_fallback: true,
            reclaim_band: 0,
            max_allocation_bytes: device,
        }
    }

    /// Override the single-allocation ceiling for unit tests.
    pub fn with_max_allocation_bytes(mut self, bytes: u64) -> Self {
        self.max_allocation_bytes = bytes;
        self
    }

    /// Override the elastic-bank device ceiling for unit tests.
    #[cfg(test)]
    pub fn with_bank_device_available(mut self, bytes: u64) -> Self {
        self.bank_device_available = Some(bytes);
        self
    }

    /// Attach a discrete host-RAM aperture usable ceiling for unit tests.
    pub fn with_host_aperture(mut self, usable: u64) -> Self {
        self.host_aperture_static = Some(usable);
        if let Some(host) = &mut self.host {
            host.capacity = host.capacity.min(usable);
            host.available = host.available.min(usable);
        }
        self
    }

    /// Partition shared host-RAM and discrete host-aperture budgets across
    /// `ranks` concurrent mesh ranks in one process so banked `host_slots`
    /// never over-subscribe physical `HostRam` by `P`x or Windows WDDM's
    /// shared non-local aperture (`P`-way accounting across `P >= 2` WDDM
    /// adapters, #714).
    pub fn partition_for_mesh(mut self, ranks: usize, is_wddm: bool) -> Self {
        if ranks < 2 {
            return self;
        }
        let p = ranks as u64;
        if let Some(host) = &mut self.host {
            host.available /= p;
            host.capacity /= p;
            if let Some(aperture) = self.host_aperture_static {
                let share = seismic::shared_discrete_host_aperture_share(is_wddm, aperture, ranks);
                host.capacity = host.capacity.min(share);
                host.available = host.available.min(share);
            }
            if let Some(live_aperture) = self.host_aperture_live {
                let share =
                    seismic::shared_discrete_host_aperture_share(is_wddm, live_aperture, ranks);
                host.available = host.available.min(share);
            }
        }
        if let Some(unified) = &mut self.unified_host_ram {
            unified.available /= p;
            unified.capacity /= p;
        }
        if let Some(os) = &mut self.unified_os_ram {
            os.available /= p;
            os.capacity /= p;
        }
        self
    }

    /// Attach a physical host RAM budget for unified Metal tests where the
    /// wired GPU ceiling (`self.device`) lies below host RAM supply.
    pub fn with_unified_host_ram(mut self, bytes: u64) -> Self {
        self.unified_host_ram = Some(StoreBudget {
            store: self.device.store,
            role: DomainRole::Allocation,
            capacity: bytes,
            available: bytes,
        });
        self
    }

    /// Credit the worker process's already-resident untracked host footprint
    /// (`phys_footprint - ledger_allocated`) back onto the host-RAM budget
    /// (clamped to `capacity` and bounded per charge to the subset of
    /// `host_process` that can already be resident at this phase). At live
    /// load (`device opened`), OS `supply` already excludes the worker's own
    /// resident host memory, while `AssessmentMemoryCharge::host_bytes()`
    /// accounts for the worker's total host memory rather than only its
    /// post-open delta.
    ///
    /// - Before `prepare_programs`, caps the credit at
    ///   `host_process.runtime + host_process.vocabulary` so not-yet-allocated
    ///   `host_process.programs`, sealed/bound graphs, and host tables are
    ///   never erased, and excess process RSS never fabricates headroom.
    /// - On wired-ceiling unified Metal (`self.unified_host_ram.is_some()`),
    ///   credits `unified_host_ram.available` without altering the Metal wired
    ///   ceiling (`self.device`).
    /// - On unwired unified memory (`self.host.is_none()` and
    ///   `self.unified_host_ram.is_none()`, e.g. Linux/Windows CUDA or Vulkan
    ///   UMA), `self.device` IS host RAM, so credits `self.device.available`.
    /// - On split discrete GPUs (`self.host.is_some()`), credits `host.available`
    ///   (capped at `host.capacity`) without altering `self.device` (VRAM).
    pub fn credit_own_host_footprint(mut self, own_untracked: u64) -> Self {
        self.own_host_credit = own_untracked;
        self
    }

    /// [`Self::credit_own_host_footprint`] after `prepare_programs` has
    /// already loaded native kernels into this process, so `own_untracked`
    /// may also overlap with `HostProcessBytes::programs` (while still never
    /// erasing not-yet-allocated sealed/bound graphs or host tables).
    pub fn credit_prepared_host_footprint(mut self, own_untracked: u64) -> Self {
        self.programs_prepared = true;
        self.credit_own_host_footprint(own_untracked)
    }

    fn effective_host_credit(&self, charge: &AssessmentMemoryCharge) -> u64 {
        if self.own_host_credit == 0 {
            return 0;
        }
        let process = charge.bounds.host_process;
        let resident_baseline = process
            .runtime
            .saturating_add(process.vocabulary)
            .saturating_add(if self.programs_prepared { process.programs } else { 0 });
        self.own_host_credit.min(resident_baseline)
    }

    fn credited_for(&self, charge: &AssessmentMemoryCharge) -> Self {
        let credit = self.effective_host_credit(charge);
        if credit == 0 {
            return *self;
        }
        let mut credited = *self;
        if let Some(ram) = credited.unified_host_ram.as_mut() {
            ram.available = ram.available.saturating_add(credit).min(ram.capacity);
        } else if let Some(host) = credited.host.as_mut() {
            host.available = host.available.saturating_add(credit).min(host.capacity);
        } else {
            if let Some(os) = credited.unified_os_ram.as_mut() {
                os.available = os.available.saturating_add(credit).min(os.capacity);
            }
            credited.device.available = credited
                .device
                .available
                .saturating_add(credit)
                .min(credited.device.capacity);
        }
        credited
    }

    /// Whether `place_whole_resident`, `load_confirm` (for non-banked plans),
    /// and `place_whole_streamable` may admit resident plans via startup-only
    /// fallback when live headroom sits below structural capacity.
    pub fn allows_startup_fallback(&self) -> bool {
        self.allows_startup_fallback
    }

    /// Structural capacity of the device allocation store.
    pub fn capacity(&self) -> u64 {
        self.device.capacity
    }

    /// Available bytes in the device allocation store.
    pub fn available(&self) -> u64 {
        self.device.available
    }

    /// Remaining spare bytes in the device allocation store beside
    /// `committed_device_bytes`: uses actual live available room when it
    /// covers `committed_device_bytes`, and falls back to structural
    /// `capacity.saturating_sub(committed_device_bytes)` when live available
    /// room is already below `committed_device_bytes` so non-fitting live
    /// loads never collapse `spare_budget` to `0` and artificially inflate
    /// CUDA `2 MiB` block-packing `required_bytes`.
    pub fn device_spare_budget(&self, committed_device_bytes: u64) -> u64 {
        if self.device.available >= committed_device_bytes {
            self.device.available - committed_device_bytes
        } else {
            self.device.capacity.saturating_sub(committed_device_bytes)
        }
    }

    fn from_fit(
        topology: &DeviceTopology,
        executor: &Executor,
        status: &Status,
        mode: FitMode,
    ) -> Result<Self, PlanError> {
        let fit = Fit::new(topology, status);
        let host_ram = topology.host_ram().id();
        let unified_host = is_unified_host(topology, executor);
        let device_placement = fit
            .placement(executor, Contract::DeviceOnly)
            .map_err(|error| PlanError::ResourcePlanning(error.to_string()))?;
        let device_store = if unified_host {
            host_ram
        } else {
            executor
                .paths(Contract::DeviceOnly)
                .first()
                .and_then(|id| topology.access_path(*id))
                .map(|path| path.store())
                .ok_or_else(|| {
                    PlanError::ResourcePlanning("executor has no device storage path".into())
                })?
        };
        let device_user_limit = status.sample.memory_limits.for_store(topology, device_store);
        let device_user_cap = if unified_host {
            status.sample.host.user_cap
        } else {
            device_user_limit.max_bytes
        };
        let os_ram = status
            .sample
            .host
            .total
            .min(topology.host_ram().capacity().value);
        let (device_policy, dedicated) = StoreReservePolicy::from_executor_with_limits(
            topology,
            executor,
            &status.sample.host,
            device_placement.stable_bytes,
            device_user_limit,
        );
        // Physical/OS ceiling before applying `user_cap`, so `StoreReservePolicy::compute`
        // deducts OS/driver scarcity reserves from physical/OS capacity and applies
        // `user_cap` as a final upper bound without double-penalizing tight user caps.
        let os_device_stable_bytes = if device_user_cap.is_some() {
            let mut unclamped_status = status.clone();
            unclamped_status.sample.host.user_cap = None;
            unclamped_status.sample.memory_limits.host.max_bytes = None;
            unclamped_status.sample.memory_limits.vram.max_bytes = None;
            for lim in unclamped_status.sample.memory_limits.devices.values_mut() {
                lim.max_bytes = None;
            }
            Fit::new(topology, &unclamped_status)
                .placement(executor, Contract::DeviceOnly)
                .map_or(device_placement.stable_bytes, |p| p.stable_bytes)
        } else {
            device_placement.stable_bytes
        };
        let os_device_ceiling_bytes = if mode == FitMode::Live && device_user_cap.is_some() {
            let mut unclamped_status = status.clone();
            unclamped_status.sample.host.user_cap = None;
            unclamped_status.sample.memory_limits.host.max_bytes = None;
            unclamped_status.sample.memory_limits.vram.max_bytes = None;
            for lim in unclamped_status.sample.memory_limits.devices.values_mut() {
                lim.max_bytes = None;
            }
            Fit::new(topology, &unclamped_status)
                .placement(executor, Contract::DeviceOnly)
                .map_or(device_placement.ceiling_bytes, |p| p.ceiling_bytes)
        } else {
            device_placement.ceiling_bytes
        };
        let pre_cache_capacity = device_policy.static_pre_cache_capacity_with_limits(
            os_device_stable_bytes,
            os_ram,
            dedicated,
            status.sample.host.user_reserve,
            None,
        );
        let static_device_capacity = device_policy.static_capacity_with_limits(
            os_device_stable_bytes,
            os_ram,
            dedicated,
            status.sample.host.user_reserve,
            device_user_cap,
        );
        let os_static_device_capacity = device_policy.static_capacity_with_limits(
            os_device_stable_bytes,
            os_ram,
            dedicated,
            status.sample.host.user_reserve,
            None,
        );
        let host_fit_opt = if !unified_host || device_policy.is_wired_unified() {
            Some(
                fit.store(host_ram)
                    .map_err(|error| PlanError::ResourcePlanning(error.to_string()))?,
            )
        } else {
            None
        };
        let device_headroom = match mode {
            FitMode::Stable => {
                let immediate_budget = if device_policy.is_wired_unified() {
                    os_ram
                } else {
                    pre_cache_capacity
                };
                let grant = if device_policy.is_unwired_unified() {
                    Some(os_device_stable_bytes)
                } else if unified_host {
                    Some(pre_cache_capacity)
                } else {
                    None
                };
                device_policy.compute(StoreHeadroomInput {
                    mode: FitMode::Stable,
                    total: os_device_stable_bytes,
                    capacity: static_device_capacity,
                    budget: pre_cache_capacity,
                    supply_budget: os_device_stable_bytes,
                    immediate_budget,
                    others: 0,
                    grant,
                    unit: 0,
                    guarantee: 0,
                    cap: None,
                    user_cap: device_user_cap,
                    pressure: None,
                    allow_critical_veto: false,
                })
            }
            FitMode::Live => {
                let (live_grant, dedicated_grant_left) = if device_policy.is_wired_unified() {
                    let wired_grant = match status.sample.host.wired {
                        Some(wired) => {
                            let limit = match wired.limit {
                                seismic::WiredLimit::OsDefault => os_device_stable_bytes,
                                seismic::WiredLimit::Set(bytes) => {
                                    bytes.min(os_device_stable_bytes)
                                }
                            };
                            let reserve = status.sample.host.reclaim_band.min(limit);
                            // Physical RAM conservation: external wired GPU
                            // memory cannot exceed live non-free/non-cache
                            // occupied host RAM (`total - free_beyond_target -
                            // clean_cache`), matching `State::read` so stale
                            // dead-process `AGXAccelerator` counters never
                            // collapse startup `budget_available` to zero while
                            // avoiding 1 s stale `cold_reclaimable` skew.
                            let host_used = u64::try_from(
                                (i128::from(status.sample.host.total)
                                    - i128::from(status.sample.host.supply.free_beyond_target)
                                    - i128::from(status.sample.host.supply.clean_cache))
                                .max(0),
                            )
                            .unwrap_or(status.sample.host.total);
                            let effective_wired = wired.wire_count.min(host_used);
                            limit.saturating_sub(effective_wired).saturating_sub(reserve)
                        }
                        None => os_static_device_capacity,
                    };
                    (Some(wired_grant), None)
                } else if device_policy.is_unwired_unified() {
                    let mut total_left = 0u64;
                    let mut device_local_left = 0u64;
                    let mut has_device_local = false;
                    for path in executor
                        .paths(Contract::DeviceOnly)
                        .iter()
                        .filter_map(|id| topology.access_path(*id))
                    {
                        let Some(cap) = path.grant().map(|g| g.bytes.value) else {
                            continue;
                        };
                        let left = status
                            .grant_left(path)
                            .and_then(Result::ok)
                            .map_or(cap, |r| r.value.min(cap));
                        total_left = total_left.saturating_add(left);
                        if topology
                            .store(path.store())
                            .is_some_and(|s| matches!(s.kind(), seismic::StoreKind::DeviceMemory(_)))
                        {
                            has_device_local = true;
                            device_local_left = device_local_left.saturating_add(left);
                        }
                    }
                    let grant_left = total_left.min(os_device_stable_bytes);
                    (
                        Some(grant_left),
                        has_device_local.then_some(device_local_left),
                    )
                } else {
                    (None, None)
                };
                let dedicated_free = if device_policy.is_unwired_unified() {
                    match dedicated_grant_left {
                        Some(dl_left) => dedicated.min(dl_left),
                        None => live_grant.map_or(dedicated, |grant| dedicated.min(grant)),
                    }
                } else {
                    dedicated
                };
                let host_immediate_supply = u64::try_from(
                    crate::memory::supply::Reading::host(&status.sample.host)
                        .with_dedicated_free(dedicated, dedicated_free)
                        .immediate_supply()
                        .max(0),
                )
                .expect("a store's bytes fit u64");
                let live_ceiling_cap = if device_policy.is_unwired_unified() {
                    os_device_stable_bytes
                } else {
                    os_static_device_capacity
                };
                let mut live_budget = os_device_ceiling_bytes.min(live_ceiling_cap);
                if let Some(grant) = live_grant {
                    live_budget = live_budget.min(grant);
                }
                let immediate_budget = if unified_host {
                    host_immediate_supply
                } else {
                    live_budget
                };
                device_policy.compute(StoreHeadroomInput {
                    mode: FitMode::Live,
                    total: live_ceiling_cap,
                    capacity: static_device_capacity,
                    budget: live_budget,
                    supply_budget: if unified_host { os_device_ceiling_bytes } else { live_budget },
                    immediate_budget,
                    others: live_ceiling_cap.saturating_sub(live_budget),
                    grant: live_grant,
                    unit: 0,
                    guarantee: 0,
                    cap: None,
                    user_cap: device_user_cap,
                    pressure: status.sample.host.pressure,
                    allow_critical_veto: false,
                })
            }
        };
        let device_available = device_headroom.resident_budget;
        let device_capacity = match mode {
            FitMode::Stable => static_device_capacity,
            FitMode::Live if device_policy.is_unwired_unified() => {
                static_device_capacity.max(device_available)
            }
            FitMode::Live => static_device_capacity,
        };
        let device = StoreBudget {
            store: Some(device_store),
            role: DomainRole::Allocation,
            capacity: device_capacity,
            available: device_available,
        };
        let (host, host_aperture_static, host_aperture_live) = if unified_host {
            (None, None, None)
        } else {
            let host_fit = host_fit_opt.expect("invariant violated: split topology has host_fit");
            let host_aperture = discrete_host_aperture(topology, executor, status, mode);
            let host_static_usable = static_os_ram_usable(
                status.sample.host.total,
                status.sample.host.user_reserve,
                status.sample.host.user_cap,
            )
            .min(host_fit.capacity_bytes);
            let host_capacity = match host_aperture {
                Some(aperture) => host_static_usable.min(aperture.static_usable),
                None => host_static_usable,
            };
            let host_available = match mode {
                FitMode::Stable => host_capacity,
                FitMode::Live => {
                    let host_policy = StoreReservePolicy::host_for_sample(
                        &status.sample.host,
                        host_capacity,
                    );
                    let host_imm = u64::try_from(
                        crate::memory::supply::Reading::host(&status.sample.host)
                            .immediate_supply()
                            .max(0),
                    )
                    .expect("a store's bytes fit u64");
                    host_policy
                        .compute(StoreHeadroomInput {
                            mode: FitMode::Live,
                            total: status.sample.host.total,
                            capacity: host_capacity,
                            budget: host_fit.headroom_bytes,
                            supply_budget: host_fit.headroom_bytes,
                            immediate_budget: host_imm,
                            others: status
                                .sample
                                .host
                                .total
                                .saturating_sub(host_fit.headroom_bytes),
                            grant: host_aperture.map(|aperture| aperture.live_usable),
                            unit: 0,
                            guarantee: 0,
                            cap: None,
                            user_cap: status.sample.host.user_cap,
                            pressure: status.sample.host.pressure,
                            allow_critical_veto: false,
                        })
                        .pinned_budget
                        .min(host_capacity)
                }
            };
            (
                Some(StoreBudget {
                    store: Some(host_ram),
                    role: DomainRole::Staging,
                    capacity: host_capacity,
                    available: host_available,
                }),
                host_aperture.map(|a| a.static_usable),
                (mode == FitMode::Live)
                    .then(|| host_aperture.map(|a| a.live_usable))
                    .flatten(),
            )
        };
        let unified_host_ram = if device_policy.is_wired_unified() {
            let host_fit = host_fit_opt.expect("invariant violated: wired unified has host_fit");
            // Reserve baseline OS working-set headroom in static sizing so
            // Auto (`user_cap = None`) never budgets `device + host` up to
            // 100% of physical RAM on macOS (#620), while preserving the
            // `available == capacity` invariant for `MemoryBudget::stable`.
            let stable_usable = static_os_ram_usable(
                status.sample.host.total,
                status.sample.host.user_reserve,
                status.sample.host.user_cap,
            )
            .min(host_fit.capacity_bytes);
            let (host_capacity, host_available) = match mode {
                FitMode::Stable => (stable_usable, stable_usable),
                FitMode::Live => (
                    stable_usable.max(host_fit.headroom_bytes),
                    host_fit.headroom_bytes,
                ),
            };
            Some(StoreBudget {
                store: Some(host_ram),
                role: DomainRole::Allocation,
                capacity: host_capacity,
                available: host_available,
            })
        } else {
            None
        };
        let unified_os_ram = (unified_host && dedicated > 0).then(|| {
            let stable_usable = static_os_ram_usable(
                os_ram,
                status.sample.host.user_reserve,
                status.sample.host.user_cap,
            );
            let (os_capacity, os_available) = match mode {
                FitMode::Stable => (stable_usable, stable_usable),
                FitMode::Live => {
                    let raw_avail = u64::try_from(
                        crate::memory::supply::Reading::host(&status.sample.host)
                            .immediate_supply()
                            .max(0),
                    )
                    .expect("a store's bytes fit u64");
                    let avail = status
                        .sample
                        .host
                        .user_cap
                        .map_or(raw_avail, |cap| raw_avail.min(cap));
                    (stable_usable.max(avail), avail)
                }
            };
            StoreBudget {
                store: Some(host_ram),
                role: DomainRole::Staging,
                capacity: os_capacity,
                available: os_available,
            }
        });
        let wired_immediate_available = match mode {
            FitMode::Stable => None,
            FitMode::Live => (device_policy.is_wired_unified()
                && status.sample.host.wired.is_some())
            .then(|| device_headroom.pinned_budget.min(device_available)),
        };
        let bank_device_available = (device_headroom.elastic_bank_budget
            < device_headroom.resident_budget)
            .then_some(device_headroom.elastic_bank_budget.min(device_available));
        let allows_startup_fallback = !device_policy.is_unwired_unified();
        let reclaim_band = device_policy.reclaim_band();
        let max_allocation_bytes = device_headroom.max_allocation_bytes;
        Ok(Self {
            device,
            host,
            host_aperture_static,
            host_aperture_live,
            unified_host_ram,
            unified_os_ram,
            wired_immediate_available,
            bank_device_available,
            own_host_credit: 0,
            programs_prepared: false,
            allows_startup_fallback,
            reclaim_band,
            max_allocation_bytes,
        })
    }

    /// Budget for deciding whether a streamable MoE should lock all experts
    /// permanently as `PlanForm::Whole` instead of streaming (`PlanForm::Streamed`).
    ///
    /// On unified-memory Metal (`unified_host_ram.is_some()`):
    /// - On live wired-ceiling Metal (`HostGrant::Wired`), bounds
    ///   `device.available` to immediate host supply minus XNU's active
    ///   reclaim band (`wired_immediate_available`, excluding
    ///   `cold_reclaimable`) so a streamable MoE never wires permanently into
    ///   other apps' compressed/swapped pages.
    /// - Enforces the combined unified footprint (`device + host`, including
    ///   post-open compiled Metal programs, sealed/bound graphs, and host
    ///   tables) against `device.available` by collapsing `unified_host_ram`
    ///   (without crediting unwired `own_host_credit` onto the Metal wired
    ///   ceiling), so a streamable MoE whose `device` alone fits by only a few
    ///   MiB while `device + host` exceeds `device.available` cleanly rejects
    ///   `Resident` (`resident_short = Some(...)`) and selects `Streamed`
    ///   instead of failing `target import in host-ram`.
    ///
    /// Unchanged on split discrete GPUs (`host.is_some()`) and unwired unified
    /// stores (which already enforce `device + host <= device.available`).
    pub fn for_streamable_whole(&self) -> Self {
        let mut bounded = *self;
        if let Some(imm) = self.wired_immediate_available {
            bounded.device.available = bounded.device.available.min(imm);
        }
        if bounded.unified_host_ram.is_some() {
            bounded.unified_host_ram = None;
            bounded.own_host_credit = 0;
        }
        bounded
    }

    /// Operating cushion withheld by [`Self::for_streamable_resident`] when a
    /// streamable MoE falls back from elastic `WholeForm::Bank` to inelastic
    /// `WholeForm::Resident` (`dev_bank_cache == 0`).
    pub fn streamable_resident_cushion_bytes(&self) -> u64 {
        streamable_resident_cushion(self.device.capacity, self.reclaim_band)
    }

    /// Budget for deciding whether a streamable MoE should lock all experts
    /// permanently as inelastic `WholeForm::Resident` (`dev_bank_cache == 0`,
    /// zero elastic shrink capacity) instead of streaming (`PlanForm::Streamed`).
    ///
    /// Builds on [`Self::for_streamable_whole`] and withholds
    /// [`Self::streamable_resident_cushion_bytes`] from `device.available` and
    /// `device.capacity` so a streamable MoE that misses elastic
    /// `WholeForm::Bank` never locks into inelastic `WholeForm::Resident` with
    /// `<1%` margin and crashes with `FloorShort` on Request 1 at the first OS
    /// RAM jitter or `dev_guarantee` spike, while models with ample headroom
    /// still choose `WholeForm::Resident` cleanly.
    pub fn for_streamable_resident(&self) -> Self {
        let mut bounded = self.for_streamable_whole();
        let cushion = streamable_resident_cushion(bounded.device.capacity, self.reclaim_band);
        bounded.device.available = bounded.device.available.saturating_sub(cushion);
        bounded.device.capacity = bounded.device.capacity.saturating_sub(cushion);
        // Never admit inelastic `WholeForm::Resident` via startup-only fallback
        // above live headroom minus the cushion on a streamable MoE: elastic
        // `PlanForm::Streamed` can hold nearly all experts with full
        // `FloorShort` immunity instead of locking in with zero shrink room.
        bounded.allows_startup_fallback = false;
        bounded
    }

    /// Budget for sizing elastic expert-bank slots above the mandatory bank
    /// floor (`settle_bank_at` and `fit_bank_slots_at_paths`), bounding
    /// `device.available` by the discrete elastic-bank ceiling
    /// (`bank_device_available`: `DiscreteCacheReservePolicy::safe_occupancy`
    /// on static/status budgets and `Estimate::import_room()` on live ledgers)
    /// while leaving resident and bank-floor admissibility against full
    /// `self.device.available` untouched.
    pub fn for_elastic_bank(&self) -> Self {
        let mut bounded = *self;
        if let Some(bank_avail) = self.bank_device_available {
            bounded.device.available = bounded.device.available.min(bank_avail);
        }
        bounded
    }

    /// Elastic-bank-only VRAM reserve withheld by [`Self::for_elastic_bank`]
    /// (`device.available - for_elastic_bank().device.available`).
    pub fn elastic_bank_reserve_bytes(&self) -> u64 {
        self.device
            .available
            .saturating_sub(self.for_elastic_bank().device.available)
    }

    /// Full per-store fit of `charge` against this budget via the single
    /// [`AssessmentMemoryCharge::store_demands`] decomposition.
    pub fn fit(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
        charge: &AssessmentMemoryCharge,
    ) -> Result<AssessmentFit, PlanError> {
        let demands = charge
            .store_demands(topology, executor)
            .map_err(PlanError::ResourcePlanning)?;
        self.fit_assessment_demands(topology, executor, charge, demands)
    }

    /// Full per-store fit of a whole-resident `charge` (including serving-only
    /// elastic `idle_class_demand` at `charge.held_pass`, even at `places == 1`)
    /// against this budget via [`AssessmentMemoryCharge::resident_store_demands`].
    pub fn fit_resident(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
        charge: &AssessmentMemoryCharge,
    ) -> Result<AssessmentFit, PlanError> {
        let demands = charge
            .resident_store_demands(topology, executor, true)
            .map_err(PlanError::ResourcePlanning)?;
        self.fit_assessment_demands(topology, executor, charge, demands)
    }

    fn fit_assessment_demands(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
        charge: &AssessmentMemoryCharge,
        demands: StoreDemands,
    ) -> Result<AssessmentFit, PlanError> {
        let budget = self.credited_for(charge);
        let domain_fit = |budget: StoreBudget, store: StoreId, required: u64| -> Result<DomainFit, PlanError> {
            let remaining_bytes = if required <= budget.available {
                i64::try_from(budget.available - required)
                    .map_err(|_| PlanError::Arithmetic("fit remainder exceeds i64"))?
            } else {
                -i64::try_from(required - budget.available)
                    .map_err(|_| PlanError::Arithmetic("fit deficit exceeds i64"))?
            };
            Ok(DomainFit {
                role: budget.role,
                domain: store,
                capacity_bytes: budget.available,
                required_bytes: required,
                remaining_bytes,
            })
        };
        let host_ram = topology.host_ram().id();
        let domains = match demands {
            StoreDemands::Unified { device, host } => {
                let store = budget.device.store.unwrap_or(host_ram);
                let total = device.saturating_add(host);
                match (budget.unified_host_ram, budget.unified_os_ram) {
                    (Some(ram), _) => {
                        let wired_margin = i128::from(budget.device.available) - i128::from(device);
                        let ram_margin = i128::from(ram.available) - i128::from(total);
                        if wired_margin <= ram_margin {
                            vec![domain_fit(budget.device, store, device)?]
                        } else {
                            vec![domain_fit(ram, store, total)?]
                        }
                    }
                    (None, Some(os)) => {
                        let total_margin = i128::from(budget.device.available) - i128::from(total);
                        let os_margin = i128::from(os.available) - i128::from(host);
                        if os_margin < 0 && os_margin < total_margin {
                            vec![domain_fit(
                                StoreBudget {
                                    role: DomainRole::Allocation,
                                    ..os
                                },
                                host_ram,
                                host,
                            )?]
                        } else {
                            vec![domain_fit(budget.device, store, total)?]
                        }
                    }
                    (None, None) => vec![domain_fit(budget.device, store, total)?],
                }
            }
            StoreDemands::Split { device, host } => {
                let device_store = match budget.device.store {
                    Some(store) => store,
                    None => executor
                        .paths(Contract::DeviceOnly)
                        .first()
                        .and_then(|id| topology.access_path(*id))
                        .map(|path| path.store())
                        .ok_or_else(|| {
                            PlanError::ResourcePlanning("executor has no device storage path".into())
                        })?,
                };
                let mut domains = vec![domain_fit(budget.device, device_store, device)?];
                if let Some(host_budget) = budget.host {
                    let host_store = host_budget.store.unwrap_or(host_ram);
                    domains.push(domain_fit(host_budget, host_store, host)?);
                }
                domains
            }
        };
        let mut verdict = domains
            .iter()
            .filter_map(|domain| {
                Some((
                    domain.domain,
                    NonZeroU64::new(domain.remaining_bytes.min(0).unsigned_abs())?,
                ))
            })
            .max_by_key(|&(_, deficit_bytes)| deficit_bytes)
            .map_or(AssessmentFitVerdict::Fits, |(limiting, deficit_bytes)| {
                AssessmentFitVerdict::DoesNotFit {
                    limiting,
                    deficit_bytes,
                }
            });
        if let Some(alloc_deficit) = self.single_allocation_shortfall(charge) {
            let device_store = domains[0].domain;
            let replace = match verdict {
                AssessmentFitVerdict::Fits => true,
                AssessmentFitVerdict::DoesNotFit { deficit_bytes, .. } => {
                    alloc_deficit > deficit_bytes
                }
            };
            if replace {
                verdict = AssessmentFitVerdict::DoesNotFit {
                    limiting: device_store,
                    deficit_bytes: alloc_deficit,
                };
            }
        }
        Ok(AssessmentFit { verdict, domains })
    }

    /// Bytes left in the device allocation store beside `draft`'s mandatory
    /// part (`mandatory`).
    pub fn room(
        &self,
        draft: &ExecutionPlanDraft,
        mandatory: &AssessmentMemoryCharge,
    ) -> Result<u64, PlanError> {
        let budget = self.credited_for(mandatory);
        let demands = mandatory
            .store_demands(draft.device().topology(), draft.device().executor())
            .map_err(PlanError::ResourcePlanning)?;
        Ok(match demands {
            StoreDemands::Unified { device, host } => match budget.unified_host_ram {
                Some(ram) => budget
                    .device
                    .available
                    .saturating_sub(device)
                    .min(ram.available.saturating_sub(device.saturating_add(host))),
                None => budget.device.available.saturating_sub(device.saturating_add(host)),
            },
            StoreDemands::Split { device, .. } => budget.device.available.saturating_sub(device),
        })
    }

    /// Whether live available headroom is strictly below structural capacity
    /// on any store (`MemoryBudget::stable` always has `available == capacity`).
    pub fn live_below_capacity(&self) -> bool {
        self.device.available < self.device.capacity
            || self.host.is_some_and(|h| h.available < h.capacity)
            || self.unified_host_ram.is_some_and(|h| h.available < h.capacity)
            || self.unified_os_ram.is_some_and(|h| h.available < h.capacity)
    }

    /// Shortfall in bytes when a single device allocation in `charge` exceeds
    /// `self.max_allocation_bytes`, or `None` when every single allocation fits.
    pub(crate) fn single_allocation_shortfall(
        &self,
        charge: &AssessmentMemoryCharge,
    ) -> Option<NonZeroU64> {
        NonZeroU64::new(
            charge
                .largest_single_allocation_bytes
                .saturating_sub(self.max_allocation_bytes),
        )
    }

    fn with_single_allocation_cap(
        &self,
        mut fit: WholeFit,
        charge: &AssessmentMemoryCharge,
    ) -> WholeFit {
        let Some(alloc_short) = self.single_allocation_shortfall(charge) else {
            return fit;
        };
        if fit.short.is_none_or(|existing| alloc_short > existing) {
            fit.short = Some(alloc_short);
            fit.limiting = Some(DomainRole::Allocation);
            fit.limiting_required = charge.largest_single_allocation_bytes;
            fit.limiting_available = self.max_allocation_bytes;
            fit.single_allocation_short = true;
        }
        fit
    }

    /// Whether `charge`'s full served-context workload fits every store's
    /// structural `capacity` and the device's `max_allocation_bytes` ceiling,
    /// independently of momentary live headroom.
    pub fn fits_capacity(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
    ) -> Result<bool, PlanError> {
        if charge.largest_single_allocation_bytes > self.max_allocation_bytes {
            return Ok(false);
        }
        let demands = charge
            .store_demands(draft.device().topology(), draft.device().executor())
            .map_err(PlanError::ResourcePlanning)?;
        Ok(self.fits_demands_capacity(demands))
    }

    /// Whether a whole-resident plan's structural demand (including serving-only
    /// `idle_class_demand` under actual store contracts, even at `places == 1`
    /// when a 1-place elastic prefill arena exceeds the shared startup arena,
    /// maxed against qualification/loading peaks) fits every store's structural
    /// `capacity` and the device's `max_allocation_bytes` ceiling.
    pub fn fits_resident_capacity(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
        _places: u64,
    ) -> Result<bool, PlanError> {
        if charge.largest_single_allocation_bytes > self.max_allocation_bytes {
            return Ok(false);
        }
        let demands = charge
            .resident_store_demands(draft.device().topology(), draft.device().executor(), true)
            .map_err(PlanError::ResourcePlanning)?;
        Ok(self.fits_demands_capacity(demands))
    }

    fn fits_demands_capacity(&self, demands: StoreDemands) -> bool {
        match demands {
            StoreDemands::Unified { device, host } => match (self.unified_host_ram, self.unified_os_ram) {
                (Some(ram), _) => {
                    device <= self.device.capacity
                        && device.saturating_add(host) <= ram.capacity
                }
                (None, Some(os)) => {
                    device.saturating_add(host) <= self.device.capacity && host <= os.capacity
                }
                (None, None) => device.saturating_add(host) <= self.device.capacity,
            },
            StoreDemands::Split { device, host } => {
                device <= self.device.capacity && self.host.is_none_or(|h| host <= h.capacity)
            }
        }
    }

    /// Fit of `draft` charged `charge` as a whole plan against this budget.
    pub fn fit_whole(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
    ) -> Result<WholeFit, PlanError> {
        let demands = charge
            .store_demands(draft.device().topology(), draft.device().executor())
            .map_err(PlanError::ResourcePlanning)?;
        Ok(self.with_single_allocation_cap(self.credited_for(charge).fit_demands(demands), charge))
    }

    /// Fit of a whole-resident plan against this budget using
    /// [`AssessmentMemoryCharge::resident_store_demands`] (pricing
    /// `max(qualification, loading, serving + idle)` per store, including any
    /// 1-place elastic prefill arena beyond the shared startup arena).
    pub fn fit_whole_resident(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
        _places: u64,
    ) -> Result<WholeFit, PlanError> {
        let demands = charge
            .resident_store_demands(draft.device().topology(), draft.device().executor(), true)
            .map_err(PlanError::ResourcePlanning)?;
        Ok(self.with_single_allocation_cap(self.credited_for(charge).fit_demands(demands), charge))
    }

    /// Fit of `draft`'s actual startup peak (`AssessmentMemoryCharge::startup_store_demands`,
    /// excluding elastic KV history allocated on demand after load) against
    /// this budget's live available headroom.
    pub fn fit_startup(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
    ) -> Result<WholeFit, PlanError> {
        let demands = charge
            .startup_store_demands(draft.device().topology(), draft.device().executor())
            .map_err(PlanError::ResourcePlanning)?;
        Ok(self.with_single_allocation_cap(self.credited_for(charge).fit_demands(demands), charge))
    }

    pub(crate) fn fit_demands(&self, demands: StoreDemands) -> WholeFit {
        let device_avail = self.device.available;
        match demands {
            StoreDemands::Unified { device, host } => {
                let total = device.saturating_add(host);
                match (self.unified_host_ram, self.unified_os_ram) {
                    (Some(ram), _) => {
                        let wired_short = device.saturating_sub(device_avail);
                        let ram_short = total.saturating_sub(ram.available);
                        if wired_short >= ram_short {
                            let short = NonZeroU64::new(wired_short);
                            WholeFit {
                                available: device_avail,
                                needed: device,
                                short,
                                limiting: short.map(|_| DomainRole::Allocation),
                                limiting_required: device,
                                limiting_available: device_avail,
                                single_allocation_short: false,
                            }
                        } else {
                            let short = NonZeroU64::new(ram_short);
                            WholeFit {
                                available: ram.available,
                                needed: total,
                                short,
                                limiting: short.map(|_| DomainRole::Allocation),
                                limiting_required: total,
                                limiting_available: ram.available,
                                single_allocation_short: false,
                            }
                        }
                    }
                    (None, Some(os)) => {
                        let total_short = total.saturating_sub(device_avail);
                        let os_short = host.saturating_sub(os.available);
                        if total_short >= os_short {
                            let short = NonZeroU64::new(total_short);
                            WholeFit {
                                available: device_avail,
                                needed: total,
                                short,
                                limiting: short.map(|_| DomainRole::Allocation),
                                limiting_required: total,
                                limiting_available: device_avail,
                                single_allocation_short: false,
                            }
                        } else {
                            let short = NonZeroU64::new(os_short);
                            WholeFit {
                                available: device_avail,
                                needed: total,
                                short,
                                limiting: short.map(|_| DomainRole::Staging),
                                limiting_required: host,
                                limiting_available: os.available,
                                single_allocation_short: false,
                            }
                        }
                    }
                    (None, None) => {
                        let short = NonZeroU64::new(total.saturating_sub(device_avail));
                        WholeFit {
                            available: device_avail,
                            needed: total,
                            short,
                            limiting: short.map(|_| DomainRole::Allocation),
                            limiting_required: total,
                            limiting_available: device_avail,
                            single_allocation_short: false,
                        }
                    }
                }
            }
            StoreDemands::Split { device, host } => {
                let device_short = device.saturating_sub(device_avail);
                let (host_avail, host_short) = match self.host {
                    Some(h) => (h.available, host.saturating_sub(h.available)),
                    None => (u64::MAX, 0),
                };
                if device_short >= host_short {
                    let short = NonZeroU64::new(device_short);
                    WholeFit {
                        available: device_avail,
                        needed: device,
                        short,
                        limiting: short.map(|_| DomainRole::Allocation),
                        limiting_required: device,
                        limiting_available: device_avail,
                        single_allocation_short: false,
                    }
                } else {
                    let short = NonZeroU64::new(host_short);
                    WholeFit {
                        available: device_avail,
                        needed: device,
                        short,
                        limiting: short.map(|_| DomainRole::Staging),
                        limiting_required: host,
                        limiting_available: host_avail,
                        single_allocation_short: false,
                    }
                }
            }
        }
    }

    /// `(available, required)` in host RAM beside `charge`'s host store demand
    /// plus `growth` bytes, or `None` on unified stores.
    fn host_available_and_required(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
        growth: u64,
    ) -> Result<Option<(u64, u64)>, PlanError> {
        let Some(host) = self.host else {
            return Ok(None);
        };
        let host_demand = charge
            .store_demands(draft.device().topology(), draft.device().executor())
            .map_err(PlanError::ResourcePlanning)?
            .host_store_bytes()
            .expect("invariant violated: a linked host tier requires split device and host stores");
        let required = host_demand
            .checked_add(growth)
            .ok_or(PlanError::Arithmetic("a load's host charge overflows"))?;
        Ok(Some((host.available, required)))
    }

    /// Host RAM left beside `charge`'s host store demand plus `growth` bytes
    /// (for sizing a linked host tier): negative where it does not fit.
    pub fn host_left(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
        growth: u64,
    ) -> Result<i64, PlanError> {
        let Some((available, required)) = self.host_available_and_required(draft, charge, growth)? else {
            return Ok(i64::MAX);
        };
        i64::try_from(available)
            .and_then(|room| i64::try_from(required).map(|demand| room - demand))
            .map_err(|_| PlanError::Arithmetic("a host tier's room exceeds i64"))
    }

    /// Host-RAM shortfall beside `charge`'s host store demand plus `growth`
    /// bytes: `Some((required, available, deficit_bytes))` when `required`
    /// exceeds `host.available`, or `None` when it fits (or on unified stores).
    pub fn host_shortfall(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
        growth: u64,
    ) -> Result<Option<(u64, u64, NonZeroU64)>, PlanError> {
        let Some((available, required)) = self.host_available_and_required(draft, charge, growth)? else {
            return Ok(None);
        };
        Ok(NonZeroU64::new(required.saturating_sub(available))
            .map(|deficit| (required, available, deficit)))
    }
}

/// Multi-device memory budget across `P >= 1` device allocation stores plus
/// optional shared host RAM / unified host RAM budgets.
///
/// For `P == 1`, [`MeshBudget::single`] carries the exact same `StoreBudget`s
/// as [`MemoryBudget`] with zero semantic divergence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshBudget {
    /// Per-rank device allocation store budgets (`len >= 1`).
    pub devices: Vec<StoreBudget>,
    /// Shared host RAM staging store on split (discrete GPU) topologies;
    /// `None` on unified memory.
    pub host: Option<StoreBudget>,
    /// Physical host RAM budget on unified Metal where `devices[0]` is bounded
    /// by the wired GPU working-set ceiling.
    pub unified_host_ram: Option<StoreBudget>,
    /// OS-managed host RAM budget on asymmetric BIOS-split unwired unified GPUs.
    pub unified_os_ram: Option<StoreBudget>,
    /// Live immediate-supply wired headroom on unified Metal (`P == 1` only).
    wired_immediate_available: Option<u64>,
    /// Per-rank elastic-bank device ceiling (`len == devices.len()`).
    bank_device_available: Vec<Option<u64>>,
    /// Own untracked host footprint credit (shared across all `P >= 1` ranks in the process).
    own_host_credit: u64,
    /// Whether `prepare_programs` has completed for this process (`P >= 1`).
    programs_prepared: bool,
    /// Whether `place_whole_streamable` may use startup-only resident fallback.
    allows_startup_fallback: bool,
    reclaim_band: Vec<u64>,
    /// Per-rank maximum single device allocation bytes (`len == devices.len()`).
    pub max_allocation_bytes: Vec<u64>,
}

impl MeshBudget {
    /// Construct the `P == 1` degenerate mesh budget from a single-device
    /// [`MemoryBudget`].
    pub fn single(budget: MemoryBudget) -> Self {
        Self {
            devices: vec![budget.device],
            host: budget.host,
            unified_host_ram: budget.unified_host_ram,
            unified_os_ram: budget.unified_os_ram,
            wired_immediate_available: budget.wired_immediate_available,
            bank_device_available: vec![budget.bank_device_available],
            own_host_credit: budget.own_host_credit,
            programs_prepared: budget.programs_prepared,
            allows_startup_fallback: budget.allows_startup_fallback,
            reclaim_band: vec![budget.reclaim_band],
            max_allocation_bytes: vec![budget.max_allocation_bytes],
        }
    }

    /// Construct a `P >= 1` mesh budget from per-rank [`MemoryBudget`]s.
    ///
    /// Discrete ranks share one physical host RAM store; its effective
    /// available headroom is the minimum across discrete ranks.
    pub fn from_budgets(budgets: Vec<MemoryBudget>) -> Result<Self, PlanError> {
        if budgets.is_empty() {
            return Err(PlanError::ResourcePlanning(
                "mesh budget requires at least one device".into(),
            ));
        }
        let devices = budgets.iter().map(|b| b.device).collect();
        let bank_device_available = budgets.iter().map(|b| b.bank_device_available).collect();
        let reclaim_band = budgets.iter().map(|b| b.reclaim_band).collect();
        let max_allocation_bytes = budgets.iter().map(|b| b.max_allocation_bytes).collect();
        let host = budgets.iter().filter_map(|b| b.host).reduce(|a, b| StoreBudget {
            store: a.store.or(b.store),
            role: a.role,
            capacity: a.capacity.min(b.capacity),
            available: a.available.min(b.available),
        });
        let unified_host_ram = if budgets.len() == 1 {
            budgets[0].unified_host_ram
        } else {
            None
        };
        let unified_os_ram = if budgets.len() == 1 {
            budgets[0].unified_os_ram
        } else {
            None
        };
        let wired_immediate_available = if budgets.len() == 1 {
            budgets[0].wired_immediate_available
        } else {
            None
        };
        let own_host_credit = budgets
            .iter()
            .map(|b| b.own_host_credit)
            .max()
            .unwrap_or(0);
        let programs_prepared = budgets.iter().any(|b| b.programs_prepared);
        let allows_startup_fallback = budgets.len() == 1 && budgets[0].allows_startup_fallback;
        Ok(Self {
            devices,
            host,
            unified_host_ram,
            unified_os_ram,
            wired_immediate_available,
            bank_device_available,
            own_host_credit,
            programs_prepared,
            allows_startup_fallback,
            reclaim_band,
            max_allocation_bytes,
        })
    }

    /// Synthetic mesh budget with fixed per-rank device capacities (and
    /// optional shared host RAM), for unit tests.
    pub fn fixed(devices: Vec<u64>, host: Option<u64>) -> Result<Self, PlanError> {
        if devices.is_empty() {
            return Err(PlanError::ResourcePlanning(
                "mesh budget requires at least one device".into(),
            ));
        }
        let single = devices.len() == 1;
        let bank_device_available = vec![None; devices.len()];
        let reclaim_band = vec![0; devices.len()];
        let max_allocation_bytes = devices.clone();
        Ok(Self {
            devices: devices
                .into_iter()
                .map(|bytes| StoreBudget {
                    store: None,
                    role: DomainRole::Allocation,
                    capacity: bytes,
                    available: bytes,
                })
                .collect(),
            host: host.map(|bytes| StoreBudget {
                store: None,
                role: DomainRole::Staging,
                capacity: bytes,
                available: bytes,
            }),
            unified_host_ram: None,
            unified_os_ram: None,
            wired_immediate_available: None,
            bank_device_available,
            own_host_credit: 0,
            programs_prepared: false,
            allows_startup_fallback: single,
            reclaim_band,
            max_allocation_bytes,
        })
    }

    /// Number of devices (`P >= 1`).
    pub fn rank_count(&self) -> usize {
        self.devices.len()
    }

    /// True iff `P == 1`.
    pub fn is_single(&self) -> bool {
        self.devices.len() == 1
    }

    /// Rank 0's [`MemoryBudget`].
    pub fn primary(&self) -> MemoryBudget {
        self.rank_budget(0)
            .expect("invariant violated: MeshBudget is non-empty")
    }

    /// Credit the worker process's already-resident untracked host footprint
    /// across all `P >= 1` ranks sharing `HostRam` (mirroring
    /// [`MemoryBudget::credit_own_host_footprint`]).
    pub fn credit_own_host_footprint(mut self, own_untracked: u64) -> Self {
        self.own_host_credit = own_untracked;
        self
    }

    /// [`Self::credit_own_host_footprint`] after `prepare_programs` has
    /// completed (mirroring [`MemoryBudget::credit_prepared_host_footprint`]).
    pub fn credit_prepared_host_footprint(mut self, own_untracked: u64) -> Self {
        self.programs_prepared = true;
        self.credit_own_host_footprint(own_untracked)
    }

    /// Per-rank elastic-bank VRAM reserve (`rank_budget(rank).elastic_bank_reserve_bytes()`).
    pub fn rank_elastic_bank_reserve_bytes(&self, rank: usize) -> u64 {
        self.rank_budget(rank)
            .map_or(0, |b| b.elastic_bank_reserve_bytes())
    }

    /// Per-rank [`MemoryBudget`] for `rank`, sharing the mesh's host budget
    /// and process-wide `own_host_credit` / `programs_prepared` uniformly for
    /// all `P >= 1`.
    pub fn rank_budget(&self, rank: usize) -> Option<MemoryBudget> {
        let device = *self.devices.get(rank)?;
        let max_allocation_bytes = self
            .max_allocation_bytes
            .get(rank)
            .copied()
            .unwrap_or(device.capacity);
        Some(MemoryBudget {
            device,
            host: self.host,
            host_aperture_static: None,
            host_aperture_live: None,
            unified_host_ram: (self.devices.len() == 1)
                .then_some(self.unified_host_ram)
                .flatten(),
            unified_os_ram: (self.devices.len() == 1)
                .then_some(self.unified_os_ram)
                .flatten(),
            wired_immediate_available: (self.devices.len() == 1)
                .then_some(self.wired_immediate_available)
                .flatten(),
            bank_device_available: self.bank_device_available.get(rank).copied().flatten(),
            own_host_credit: self.own_host_credit,
            programs_prepared: self.programs_prepared,
            allows_startup_fallback: self.allows_startup_fallback,
            reclaim_band: self.reclaim_band.get(rank).copied().unwrap_or(0),
            max_allocation_bytes,
        })
    }

    /// Combined structural device capacity across all ranks.
    pub fn total_device_capacity(&self) -> u64 {
        self.devices
            .iter()
            .fold(0u64, |acc, d| acc.saturating_add(d.capacity))
    }

    /// Combined available device headroom across all ranks.
    pub fn total_device_available(&self) -> u64 {
        self.devices
            .iter()
            .fold(0u64, |acc, d| acc.saturating_add(d.available))
    }

    /// Check whether per-rank device demands and shared host demand fit every
    /// rank's available budget simultaneously.
    pub fn fits_per_rank(
        &self,
        per_rank_device_bytes: &[u64],
        shared_host_bytes: u64,
    ) -> Result<bool, PlanError> {
        if per_rank_device_bytes.len() != self.devices.len() {
            return Err(PlanError::ResourcePlanning(format!(
                "mesh budget rank count mismatch: expected {}, got {}",
                self.devices.len(),
                per_rank_device_bytes.len()
            )));
        }
        for (budget, &needed) in self.devices.iter().zip(per_rank_device_bytes) {
            if needed > budget.available {
                return Ok(false);
            }
        }
        if let Some(host) = self.host {
            if shared_host_bytes > host.available {
                return Ok(false);
            }
        } else if let Some(ram) = self.unified_host_ram {
            if per_rank_device_bytes[0].saturating_add(shared_host_bytes) > ram.available {
                return Ok(false);
            }
        } else if let Some(os) = self.unified_os_ram {
            if shared_host_bytes > os.available {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod elastic_bank_budget_tests {
    use super::*;
    use seismic::{BackendName, Contract};

    /// Issues #413 (Issue C) & #382: `MemoryBudget::stable` retains physical
    /// VRAM capacity (`16 GiB`) while `MemoryBudget::live_status` tracks live
    /// dynamic `DxgiLocalBudget` (recovering when a low startup dip lifts) and
    /// bounds `for_elastic_bank()` via `DiscreteCacheReservePolicy::WddmLocal`;
    /// Linux discrete CUDA and Vulkan apply `discrete_fixed_elastic_headroom` to
    /// `for_elastic_bank()` while keeping full physical VRAM for resident plans.
    #[test]
    fn memory_budget_for_elastic_bank_matches_wddm_and_linux_cuda_policies() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let luid = [0x40, 0x80, 0x16, 0x00, 0, 0, 0, 0];
        let low_startup_dxgi = 8_000 * MIB;
        let dxgi_budget = 14_720 * MIB;

        let mut reports = seismic::fixtures::rtx3090();
        reports.cuda[0].luid = Some(luid);
        reports.cuda[0].total = 16 * GIB;
        reports.cuda[0].max_allocation = 16 * GIB;
        reports.vulkan.clear();
        let mut adapter = seismic::fixtures::lunar_lake_windows().adapters.remove(0);
        adapter.luid = luid;
        adapter.dedicated = 16 * GIB;
        adapter.shared = 32 * GIB;
        reports.adapters.push(adapter);
        let topology = seismic::fixtures::topology(&reports);
        let cuda = topology
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Cuda)
            .expect("WDDM CUDA executor");
        assert!(cuda.is_wddm());
        let path_id = cuda.paths(Contract::DeviceOnly)[0];
        let now = std::time::Instant::now();
        let host = seismic::HostSample {
            at: now,
            page_bytes: 4096,
            total: 64 * GIB,
            supply: seismic::Supply {
                free_beyond_target: (56 * GIB) as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at: now, lag: std::time::Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: None,
            psi_stall_us: None,
            lag: seismic::Lag {
                release: std::time::Duration::ZERO,
                growth: std::time::Duration::ZERO,
            },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };
        let status_with = |live_dxgi: u64| seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host,
                volumes: Vec::new(),
                executors: vec![cuda.id()],
                grants: vec![(
                    path_id,
                    Ok(seismic::Reported::new(live_dxgi, seismic::ReportedBy::DxgiLocalBudget)),
                )],
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };

        let low_status = status_with(low_startup_dxgi);
        let stable = MemoryBudget::stable(&topology, cuda, &low_status).expect("stable budget");
        let elastic_stable = stable.for_elastic_bank();
        assert_eq!(
            stable.device.capacity,
            16 * GIB,
            "WDDM stable capacity preserves physical usable VRAM (16 GiB)"
        );
        assert_eq!(
            stable.device.available,
            16 * GIB,
            "WDDM stable resident/floor budget matches physical usable VRAM"
        );
        assert_eq!(
            elastic_stable.device.available,
            16 * GIB - crate::memory::supply::wddm_local_cache_reserve(16 * GIB),
            "elastic bank stable budget applies WddmLocal reserve"
        );

        let live_low = MemoryBudget::live_status(&topology, cuda, &low_status).expect("live low budget");
        let expected_low_resident =
            low_startup_dxgi - crate::memory::supply::wddm_local_resident_reserve(low_startup_dxgi);
        let expected_low_bank =
            low_startup_dxgi - crate::memory::supply::wddm_local_cache_reserve(low_startup_dxgi);
        assert_eq!(live_low.device.capacity, 16 * GIB);
        assert_eq!(live_low.device.available, expected_low_resident);
        assert!(live_low.live_below_capacity());
        assert_eq!(
            live_low.for_elastic_bank().device.available,
            expected_low_bank,
        );

        // Live DXGI recovery above a low startup dip is observed immediately
        // without freezing discovery-time dips (#382), while preserving
        // `wddm_local_resident_reserve` on resident admission and
        // `wddm_local_cache_reserve` on elastic banks.
        let status = status_with(dxgi_budget);
        let live = MemoryBudget::live_status(&topology, cuda, &status).expect("live recovered budget");
        let expected_live_resident =
            dxgi_budget - crate::memory::supply::wddm_local_resident_reserve(dxgi_budget);
        let expected_live_bank =
            dxgi_budget - crate::memory::supply::wddm_local_cache_reserve(dxgi_budget);
        assert_eq!(live.device.available, expected_live_resident, "live budget recovers above startup dip");
        assert_eq!(live.device.capacity, 16 * GIB);
        assert!(live.live_below_capacity());
        assert_eq!(
            live.for_elastic_bank().device.available,
            expected_live_bank,
            "elastic bank live budget applies WddmLocal reserve to live DXGI budget"
        );

        // Linux discrete CUDA (`!is_wddm()`, `DiscreteCacheReservePolicy::Fixed`):
        // `for_elastic_bank()` applies `discrete_fixed_elastic_headroom` while
        // `device.available` keeps full physical VRAM for resident plans.
        let linux_top = seismic::fixtures::recorded::rtx3090();
        let linux_cuda = linux_top
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Cuda)
            .expect("Linux RTX 3090 CUDA executor");
        assert!(!linux_cuda.is_wddm());
        let linux_status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: status.sample.host,
                volumes: Vec::new(),
                executors: vec![linux_cuda.id()],
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };
        let linux_stable = MemoryBudget::stable(&linux_top, linux_cuda, &linux_status).expect("linux stable");
        assert_eq!(
            linux_stable.for_elastic_bank().device.available,
            linux_stable.device.available
                - crate::memory::supply::discrete_fixed_elastic_headroom(linux_stable.device.available),
            "Linux discrete CUDA elastic bank budget applies discrete_fixed_elastic_headroom"
        );

        // Linux discrete Vulkan (`!is_wddm()`, `DiscreteCacheReservePolicy::Fixed`, #1006):
        // shares the exact same bounded 512 MiB `discrete_fixed_elastic_headroom` as Linux CUDA.
        let linux_vk = linux_top
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Vulkan && !e.is_wddm())
            .expect("Linux RTX 3090 Vulkan executor");
        let linux_vk_status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: status.sample.host,
                volumes: Vec::new(),
                executors: vec![linux_vk.id()],
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };
        let vk_stable = MemoryBudget::stable(&linux_top, linux_vk, &linux_vk_status).expect("linux vk stable");
        assert_eq!(
            vk_stable.for_elastic_bank().device.available,
            vk_stable.device.available
                - crate::memory::supply::discrete_fixed_elastic_headroom(vk_stable.device.available),
            "Linux discrete Vulkan elastic bank budget applies discrete_fixed_elastic_headroom (#1006)"
        );
    }

    /// Workstream 4.1 parity proof: `MemoryBudget::stable`, `MemoryBudget::live_status`,
    /// `MemoryBudget::live_ledger`, and runtime `Estimate::bank_budget()` /
    /// `pinned_budget()` share the single `memory::headroom::StoreReservePolicy`
    /// authority across `Host`, `WiredUnified` (Metal), `UnwiredUnified` (Linux UMA),
    /// and `Discrete::{Fixed, WddmLocal}`, including `Critical` pressure vetoes.
    #[test]
    fn unified_headroom_parity_across_stable_live_status_live_ledger_and_estimate() {
        use crate::memory::ledger::{DeviceGrant, DeviceLedgers, Ledgers, LoadShape, Sample};
        use crate::memory::supply::{
            DiscreteCacheReservePolicy, discrete_fixed_elastic_headroom, unified_gpu_bank_reserve,
            wddm_local_cache_reserve,
        };
        use std::sync::Arc;
        use std::time::{Duration, Instant, SystemTime};

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let now = Instant::now();
        let make_host = |total: u64, free: u64, cold: u64, reclaim_band: u64| seismic::HostSample {
            at: now,
            page_bytes: 4096,
            total,
            supply: seismic::Supply {
                free_beyond_target: i64::try_from(free).unwrap(),
                clean_cache: 0,
                cold_reclaimable: cold,
            },
            reclaim_band,
            counted: seismic::Counted { at: now, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: Some(seismic::Harm { machine: 0, own: 0 }),
            pressure: Some(seismic::PressureLevel::Normal),
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };
        let make_status = |host: seismic::HostSample, exec_id: seismic::ExecutorId, grants| {
            seismic::Status {
                sample: seismic::Sample {
                    taken: SystemTime::now(),
                    host,
                    volumes: Vec::new(),
                    executors: vec![exec_id],
                    grants,
                    memory_limits: seismic::MemoryLimits::default(),
                },
                runtime: seismic::RuntimeStatus::default(),
            }
        };
        let shape = || Arc::new(LoadShape { stores: Vec::new() });

        // 1. Unwired Unified (Linux GB10 CUDA): `stable.for_elastic_bank()`,
        //    `live_status`, `live_ledger`, and `Estimate::bank_budget()` all agree
        //    on `unified_gpu_bank_reserve` and exclude `cold_reclaimable`.
        let gb10 = seismic::fixtures::recorded::gb10();
        let gb10_cuda = gb10
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Cuda)
            .expect("GB10 CUDA");
        let gb10_reclaim = 512 * MIB;
        let gb10_host = make_host(128 * GIB, 30 * GIB, 10 * GIB, gb10_reclaim);
        let gb10_status = make_status(gb10_host, gb10_cuda.id(), Vec::new());
        let expected_uma_reserve = unified_gpu_bank_reserve(gb10_reclaim, 4096, 128 * GIB);
        assert!(expected_uma_reserve > 0);

        let gb10_stable = MemoryBudget::stable(&gb10, gb10_cuda, &gb10_status).unwrap();
        let gb10_os_ram = (128 * GIB).min(gb10.host_ram().capacity().value);
        let gb10_os_reserve = crate::memory::headroom::host_os_working_set_reserve(gb10_os_ram);
        let expected_gb10_static = gb10_os_ram
            .saturating_sub(gb10_os_reserve)
            .saturating_sub(expected_uma_reserve);
        assert_eq!(gb10_stable.device.capacity, expected_gb10_static);
        assert_eq!(gb10_stable.device.available, gb10_stable.device.capacity);
        assert!(!gb10_stable.live_below_capacity());
        assert_eq!(
            gb10_stable.for_elastic_bank().device.available,
            expected_gb10_static,
            "Unwired UMA stable budget already deducts OS headroom + unified_gpu_bank_reserve"
        );

        let gb10_live_status = MemoryBudget::live_status(&gb10, gb10_cuda, &gb10_status).unwrap();
        let scope = Ledgers::new();
        let sample = Sample::scripted(scope.changes(), gb10_host);
        let (ledgers, reading) = DeviceLedgers::unified_in(&scope, shape())
            .read_granted(&sample, DeviceGrant::HostLimit { limit: 120 * GIB, dedicated: 0 });
        let gb10_live_ledger = MemoryBudget::live_ledger(&gb10, gb10_cuda, &reading, &ledgers, 0);
        let gb10_est = ledgers.device().estimate();
        assert_eq!(gb10_live_status.device.available, 30 * GIB - expected_uma_reserve);
        assert_eq!(
            gb10_live_status.device.available,
            gb10_live_ledger.device.available,
            "Unwired UMA live_status and live_ledger must agree byte-for-byte"
        );
        assert_eq!(
            gb10_live_status.for_elastic_bank().device.available,
            gb10_est.bank_budget(),
            "Unwired UMA live_status.for_elastic_bank and Estimate::bank_budget must agree byte-for-byte"
        );

        // An instantaneous Critical PSI tick with abundant free RAM does NOT
        // collapse unwired UMA admissible capacity to 0 (sustained stalls are
        // confirmed separately in `experts::bank::resize`, while scarcity/cap
        // remain owned by `Boundary`).
        let mut crit_host = gb10_host;
        crit_host.pressure = Some(seismic::PressureLevel::Critical);
        let crit_sample = Sample::scripted(scope.changes(), crit_host);
        let (crit_ledgers, _) = DeviceLedgers::unified_in(&scope, shape())
            .read_granted(&crit_sample, DeviceGrant::HostLimit { limit: 120 * GIB, dedicated: 0 });
        let crit_est = crit_ledgers.device().estimate();
        assert_eq!(
            crit_est.unwired_uma_import_room(0, 0),
            30 * GIB - expected_uma_reserve,
            "instantaneous Critical tick does not zero unwired UMA import capacity"
        );
        assert_eq!(
            crit_est.unwired_uma_settlement_room(),
            30 * GIB - expected_uma_reserve,
            "instantaneous Critical tick does not zero settlement room"
        );

        // 2. Wired Unified (Apple Silicon M4 Pro Metal): live_status, live_ledger,
        //    and Estimate agree on resident budget, wired_immediate_available, and
        //    for_elastic_bank() (excluding cold_reclaimable + reclaim_band).
        let m4 = seismic::fixtures::recorded::m4_pro();
        let metal = m4
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Metal)
            .expect("M4 Pro Metal");
        let metal_reclaim = 512 * MIB;
        let mut m4_host = make_host(64 * GIB, 24 * GIB, 12 * GIB, metal_reclaim);
        m4_host.wired = Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count: 2 * GIB,
            at: now,
        });
        let m4_status = make_status(m4_host, metal.id(), Vec::new());
        let m4_live_status = MemoryBudget::live_status(&m4, metal, &m4_status).unwrap();
        let m4_scope = Ledgers::new();
        let m4_sample = Sample::scripted(m4_scope.changes(), m4_host);
        let (m4_ledgers, m4_reading) = DeviceLedgers::unified_in(&m4_scope, shape()).read_granted(
            &m4_sample,
            DeviceGrant::Wired {
                working_set: seismic::fixtures::M4_PRO_WORKING_SET,
                left: None,
            },
        );
        let m4_live_ledger = MemoryBudget::live_ledger(&m4, metal, &m4_reading, &m4_ledgers, 0);
        let m4_est = m4_ledgers.device().estimate();
        assert_eq!(m4_live_status.device.available, m4_live_ledger.device.available);
        assert_eq!(m4_live_status.for_streamable_whole().device.available, m4_live_ledger.for_streamable_whole().device.available);
        assert_eq!(m4_live_status.for_streamable_resident().device.available, m4_live_ledger.for_streamable_resident().device.available);
        assert_eq!(m4_live_status.for_elastic_bank().device.available, m4_est.bank_budget());
        assert_eq!(m4_live_ledger.for_elastic_bank().device.available, m4_est.bank_budget());

        // 3. Discrete GPU (`Fixed`, `WddmLocal`) + `Host` staging parity.
        let rtx = seismic::fixtures::recorded::rtx3090();
        let rtx_cuda = rtx.executors().iter().find(|e| e.backend() == BackendName::Cuda).unwrap();
        let rtx_vk = rtx.executors().iter().find(|e| e.backend() == BackendName::Vulkan).unwrap();
        let split_host = make_host(64 * GIB, 20 * GIB, 8 * GIB, 256 * MIB);

        // Discrete Fixed (Linux Vulkan, #1006) + Host pinned parity:
        let vk_path = rtx_vk.paths(Contract::DeviceOnly)[0];
        let vk_cap = rtx.store(rtx.access_path(vk_path).unwrap().store()).unwrap().capacity().value;
        let vk_free = vk_cap - 2 * GIB;
        let vk_reserve = discrete_fixed_elastic_headroom(vk_cap);
        let vk_status = make_status(
            split_host,
            rtx_vk.id(),
            vec![(vk_path, Ok(seismic::Reported::new(vk_free, seismic::ReportedBy::VulkanHeapBudget)))],
        );
        let vk_live_status = MemoryBudget::live_status(&rtx, rtx_vk, &vk_status).unwrap();
        let vk_scope = Ledgers::new();
        let vk_sample = Sample::scripted(vk_scope.changes(), split_host);
        let (vk_ledgers, vk_reading) = DeviceLedgers::discrete_in(&vk_scope, shape()).read_granted(
            &vk_sample,
            DeviceGrant::Own {
                capacity: vk_cap,
                free: vk_free,
                cache_reserve: vk_reserve,
                reserve_policy: DiscreteCacheReservePolicy::Fixed,
            },
        );
        let vk_live_ledger = MemoryBudget::live_ledger(&rtx, rtx_vk, &vk_reading, &vk_ledgers, 0);
        let vk_est = vk_ledgers.device().estimate();
        assert_eq!(
            vk_live_status.for_elastic_bank().device.available,
            vk_free - vk_reserve,
        );
        assert_eq!(vk_live_status.for_elastic_bank().device.available, vk_est.bank_budget());
        assert_eq!(vk_live_ledger.for_elastic_bank().device.available, vk_est.bank_budget());
        assert_eq!(
            vk_live_status.host.unwrap().available,
            vk_live_ledger.host.unwrap().available,
            "Host staging pinned budget agrees across live_status and live_ledger"
        );
        assert_eq!(
            vk_live_status.host.unwrap().available,
            vk_ledgers.host().estimate().pinned_budget()
        );

        // Discrete Fixed (Linux CUDA) with measured primary-context reserve:
        let cuda_path = rtx_cuda.paths(Contract::DeviceOnly)[0];
        let cuda_cap = rtx.store(rtx.access_path(cuda_path).unwrap().store()).unwrap().capacity().value;
        let cuda_free = cuda_cap - GIB;
        let ctx_reserve = 320 * MIB;
        let cuda_scope = Ledgers::new();
        let cuda_sample = Sample::scripted(cuda_scope.changes(), split_host);
        let (cuda_ledgers, cuda_reading) = DeviceLedgers::discrete_in(&cuda_scope, shape()).read_granted(
            &cuda_sample,
            DeviceGrant::Own {
                capacity: cuda_cap,
                free: cuda_free,
                cache_reserve: ctx_reserve,
                reserve_policy: DiscreteCacheReservePolicy::Fixed,
            },
        );
        let cuda_live_ledger = MemoryBudget::live_ledger(&rtx, rtx_cuda, &cuda_reading, &cuda_ledgers, 0);
        assert_eq!(cuda_live_ledger.for_elastic_bank().device.available, cuda_free - ctx_reserve);
        assert_eq!(cuda_live_ledger.for_elastic_bank().device.available, cuda_ledgers.device().estimate().bank_budget());

        // Discrete WddmLocal parity:
        let wddm_scope = Ledgers::new();
        let wddm_sample = Sample::scripted(wddm_scope.changes(), split_host);
        let dxgi_budget = 14_720 * MIB;
        let expected_wddm_resident =
            dxgi_budget - crate::memory::supply::wddm_local_resident_reserve(dxgi_budget);
        let expected_wddm_bank = dxgi_budget - wddm_local_cache_reserve(dxgi_budget);
        let (wddm_ledgers, wddm_reading) = DeviceLedgers::discrete_in(&wddm_scope, shape()).read_granted(
            &wddm_sample,
            DeviceGrant::Own {
                capacity: 16 * GIB,
                free: dxgi_budget,
                cache_reserve: 0,
                reserve_policy: DiscreteCacheReservePolicy::WddmLocal,
            },
        );
        assert_eq!(
            wddm_ledgers.device().estimate().bank_budget(),
            expected_wddm_bank
        );
        assert_eq!(
            wddm_ledgers.device().estimate().wddm_resident_room(),
            expected_wddm_resident
        );
        let wddm_live_ledger =
            MemoryBudget::live_ledger(&rtx, rtx_cuda, &wddm_reading, &wddm_ledgers, 0);
        assert_eq!(wddm_live_ledger.device.available, expected_wddm_resident);
        assert_eq!(wddm_live_ledger.for_elastic_bank().device.available, expected_wddm_bank);
    }

    #[test]
    fn mesh_budget_preserves_own_host_credit_programs_prepared_and_elastic_reserves_across_ranks() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let credit = 450 * MIB;

        for p in 1..=4usize {
            let per_rank: Vec<MemoryBudget> = (0..p)
                .map(|idx| {
                    let mut b = MemoryBudget::fixed(24 * GIB, Some(64 * GIB))
                        .with_bank_device_available((24 - 1) * GIB - (idx as u64) * 64 * MIB);
                    b.host.as_mut().unwrap().capacity = 128 * GIB;
                    if idx == 0 {
                        b.credit_prepared_host_footprint(credit)
                    } else {
                        b.credit_own_host_footprint(credit / 2)
                    }
                })
                .collect();
            let mesh = MeshBudget::from_budgets(per_rank.clone()).expect("mesh budget");
            assert_eq!(mesh.rank_count(), p);
            for (rank, expected) in per_rank.iter().enumerate() {
                let rb = mesh.rank_budget(rank).expect("rank budget");
                assert_eq!(
                    rb.own_host_credit, credit,
                    "P={p} rank {rank} must preserve process-wide own_host_credit"
                );
                assert!(
                    rb.programs_prepared,
                    "P={p} rank {rank} must preserve programs_prepared"
                );
                assert_eq!(
                    mesh.rank_elastic_bank_reserve_bytes(rank),
                    expected.elastic_bank_reserve_bytes(),
                    "P={p} rank {rank} must preserve per-rank elastic_bank_reserve_bytes"
                );
            }
        }

        // Verify split discrete GPU host credit applies to `host.available` without altering VRAM.
        use crate::memory::ClaimDemand;
        use crate::planning::{AssessmentMemoryBounds, DeviceProcessBytes, HostProcessBytes, SealedGraphHostBytes};
        let rtx = seismic::fixtures::recorded::rtx3090();
        let cuda = rtx.executors().iter().find(|e| e.backend() == BackendName::Cuda).unwrap();
        let mut split = MemoryBudget::fixed(24 * GIB, Some(350 * MIB))
            .credit_own_host_footprint(GIB);
        split.host.as_mut().unwrap().capacity = 64 * GIB;
        let charge = AssessmentMemoryCharge {
            exact_resident_bytes: 4 * GIB,
            state_bytes: 0,
            startup_state_bytes: 0,
            bounds: AssessmentMemoryBounds {
                graph_bytes: 0,
                graph_upload_bytes: 0,
                recorded_graph_bytes: 0,
                recorded_graph_upload_bytes: 0,
                qualification_peak_bytes: 0,
                target_upload_peak_bytes: 0,
                target_staging_peak_bytes: 0,
                head_upload_peak_bytes: 0,
                component_upload_bytes: 0,
                vision_runtime_graph: crate::VisionGraphRuntimeBounds::default(),
                sealed_graph_host_bytes: SealedGraphHostBytes {
                    at_most: 50 * MIB,
                    at_least: 50 * MIB,
                },
                bound_graph_host_bytes: 0,
                drafter_graph_host_bytes: 0,
                host_process: HostProcessBytes {
                    runtime: 100 * MIB,
                    vocabulary: 100 * MIB,
                    programs: 300 * MIB,
                    vision: 0,
                    kernels: 0,
                },
                device_process: DeviceProcessBytes {
                    context: 0,
                    programs: 0,
                    slack: 0,
                },
            },
            serving_bytes: 4 * GIB,
            phase_b_allocation_bytes: 4 * GIB,
            allocation_bytes: 4 * GIB,
            staging_bytes: 0,
            host_table_bytes: 0,
            weight_demand: ClaimDemand::default(),
            components: None,
            deferred_bank_bytes: 0,
            binding_constant_allocations: Vec::new(),
            idle_class_demand: ClaimDemand::default(),
            held_pass: crate::PassLaunches::FLOOR,
            largest_single_allocation_bytes: 0,
        };
        // Total host = 550 MiB; available = 350 MiB + 200 MiB credit (runtime+vocab) = 550 MiB -> Fits!
        let fit = split.fit(&rtx, cuda, &charge).expect("split fit");
        assert_eq!(fit.verdict, AssessmentFitVerdict::Fits);
        // VRAM remains completely untouched by host credit.
        assert_eq!(split.credited_for(&charge).device.available, 24 * GIB);
    }

    /// Issue #492 regressions (Bug 1 + Bug 3):
    /// 1. Static `MemoryBudget::stable` on unwired APUs deducts OS headroom +
    ///    `cache_reserve`, respects Linux `amdgpu` DRM `vram_total + gtt_total`,
    ///    preserves BIOS carve-outs (never clamping 64 GiB carve-out to MemTotal),
    ///    and keeps `UnwiredUnified` structural even when `reclaim_band == 0`.
    /// 2. Windows APU with `dedicated >= raw_total` (only a `DeviceMemory` path
    ///    in `host_class_paths`) stays structurally unified across `StoreReservePolicy`,
    ///    `MemoryBudget::stable`, and `AssessmentMemoryCharge::store_demands` with
    ///    zero split-brain against `DeviceLedgers`.
    #[test]
    fn issue_492_apu_static_headroom_drm_aperture_and_windows_dedicated_ge_total_stay_unified() {
        use std::time::{Duration, Instant, SystemTime};
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let now = Instant::now();
        let make_status = |total: u64, free: u64, exec_id: seismic::ExecutorId| seismic::Status {
            sample: seismic::Sample {
                taken: SystemTime::now(),
                host: seismic::HostSample {
                    at: now,
                    page_bytes: 4096,
                    total,
                    supply: seismic::Supply {
                        free_beyond_target: i64::try_from(free).unwrap(),
                        clean_cache: 0,
                        cold_reclaimable: 0,
                    },
                    reclaim_band: 0, // zero reclaim_band must still classify as UnwiredUnified!
                    counted: seismic::Counted { at: now, lag: Duration::ZERO },
                    cold: seismic::ColdPages::default(),
                    evicted_anon: 0,
                    swap_used: 0,
                    own_reclaimed: None,
                    wired: None,
                    harm: None,
                    pressure: None,
                    psi_stall_us: None,
                    lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
                    applied_floor: 0,
                    user_reserve: 0,
                    user_cap: None,
                    commit_headroom: None,
                },
                volumes: Vec::new(),
                executors: vec![exec_id],
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };

        // 1. 32 GiB Linux APU with 512 MiB BIOS carve-out + 15.75 GiB GTT aperture:
        //    stable budget must stay below 16.25 GiB (minus cache_reserve), NOT 31.5 GiB!
        let os_ram_32 = 31 * GIB + 512 * MIB;
        let mut r32 = seismic::fixtures::linux_host(os_ram_32);
        let mut vk32 = seismic::fixtures::strix_halo_linux_vulkan();
        vk32.memory.drm = Some(seismic::DrmMemory {
            vram_total: 512 * MIB,
            gtt_total: 15 * GIB + 768 * MIB,
        });
        r32.vulkan.push(vk32);
        let topo32 = seismic::fixtures::topology(&r32);
        let exec32 = topo32.executors().iter().find(|e| e.backend() == BackendName::Vulkan).unwrap();
        let status32 = make_status(os_ram_32, 24 * GIB, exec32.id());
        let (policy32, ded32) = StoreReservePolicy::from_executor(
            &topo32,
            exec32,
            &status32.sample.host,
            16 * GIB + 256 * MIB,
        );
        assert!(policy32.is_unwired_unified(), "reclaim_band == 0 must stay UnwiredUnified");
        assert_eq!(ded32, 512 * MIB);
        let stable32 = MemoryBudget::stable(&topo32, exec32, &status32).unwrap();
        assert!(stable32.host.is_none(), "APU stays unified");
        assert!(!stable32.live_below_capacity(), "stable budget has available == capacity");
        assert!(
            stable32.device.capacity < 16 * GIB + 256 * MIB,
            "32 GiB APU with 16.25 GiB DRM aperture must deduct cache_reserve below 16.25 GiB (got {})",
            stable32.device.capacity
        );
        assert!(
            stable32.device.capacity >= 15 * GIB,
            "32 GiB APU with 16.25 GiB DRM aperture must keep >= 15 GiB usable (got {})",
            stable32.device.capacity
        );

        // 2. 128 GiB Linux Strix Halo with 64 GiB BIOS carve-out + 64 GiB MemTotal + 32 GiB GTT:
        //    stable budget preserves the 64 GiB carve-out + 32 GiB GTT minus cache_reserve (~94 GiB),
        //    NOT clamped to 64 GiB MemTotal!
        let mut r_halo = seismic::fixtures::linux_host(64 * GIB);
        let mut vk_halo = seismic::fixtures::strix_halo_linux_vulkan();
        vk_halo.memory.drm = Some(seismic::DrmMemory {
            vram_total: 64 * GIB,
            gtt_total: 32 * GIB,
        });
        r_halo.vulkan.push(vk_halo);
        let topo_halo = seismic::fixtures::topology(&r_halo);
        let exec_halo = topo_halo.executors().iter().find(|e| e.backend() == BackendName::Vulkan).unwrap();
        let status_halo = make_status(64 * GIB, 50 * GIB, exec_halo.id());
        let stable_halo = MemoryBudget::stable(&topo_halo, exec_halo, &status_halo).unwrap();
        assert!(stable_halo.host.is_none());
        assert!(
            stable_halo.device.capacity > 90 * GIB && stable_halo.device.capacity < 96 * GIB,
            "Strix Halo 64G carve-out + 32G GTT must budget ~94 GiB, got {}",
            stable_halo.device.capacity
        );

        // 3. Windows Strix Halo where BIOS dedicated (96 GB) >= Vulkan heap sum (80 GB):
        //    `host_class_paths` omits HostRam, yet `is_unified_host`, `StoreReservePolicy`,
        //    `MemoryBudget::stable`, and `StoreDemands::from_claim_demand` MUST stay unified!
        let mut r_win = seismic::fixtures::strix_halo_windows();
        r_win.vulkan[0].memory.heaps[0].bytes = 20 * seismic::fixtures::GB;
        r_win.vulkan[0].memory.heaps[1].bytes = 60 * seismic::fixtures::GB;
        let topo_win = seismic::fixtures::topology(&r_win);
        let exec_win = topo_win.executors().iter().find(|e| e.backend() == BackendName::Vulkan).unwrap();
        assert_eq!(exec_win.paths(Contract::DeviceOnly).len(), 1, "dedicated >= raw_total emits 1 DeviceMemory path");
        assert!(
            crate::platform::is_unified_host(&topo_win, exec_win),
            "Windows APU with dedicated >= raw_total must still be unified host"
        );
        let status_win = make_status(
            seismic::fixtures::STRIX_HALO_WINDOWS_HOST,
            20 * seismic::fixtures::GB,
            exec_win.id(),
        );
        let (policy_win, ded_win) = StoreReservePolicy::from_executor(
            &topo_win,
            exec_win,
            &status_win.sample.host,
            80 * seismic::fixtures::GB,
        );
        assert!(policy_win.is_unwired_unified(), "must not misclassify as Discrete");
        assert_eq!(ded_win, 80 * seismic::fixtures::GB);
        let stable_win = MemoryBudget::stable(&topo_win, exec_win, &status_win).unwrap();
        assert!(stable_win.host.is_none(), "must NOT split into separate host store");
        let demands = crate::planning::StoreDemands::from_claim_demand(
            &topo_win,
            exec_win,
            crate::memory::ClaimDemand {
                device: 10 * GIB,
                host: 2 * GIB,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(demands, crate::planning::StoreDemands::Unified { .. }),
            "must classify StoreDemands as Unified, not Split"
        );
    }

    /// Windows WDDM `NON_LOCAL` (Shared GPU Memory) ceiling and single-owner
    /// reserve (`wddm_non_local_reserve`) bound `MemoryBudget::stable`,
    /// `MemoryBudget::live_status`, and `MemoryBudget::live_ledger` identically
    /// for both CUDA and Vulkan discrete GPUs, while leaving Linux CUDA and
    /// unified memory completely untouched.
    #[test]
    fn wddm_non_local_host_aperture_bounds_stable_live_status_and_live_ledger() {
        use crate::memory::ledger::{DeviceGrant, DeviceLedgers, Ledgers, LoadShape, Sample};
        use crate::memory::headroom::DiscreteCacheReservePolicy;
        use std::sync::Arc;

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let now = std::time::Instant::now();
        let make_host = |total: u64, free: u64| seismic::HostSample {
            at: now,
            page_bytes: 4096,
            total,
            supply: seismic::Supply {
                free_beyond_target: free as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at: now, lag: std::time::Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: None,
            psi_stall_us: None,
            lag: seismic::Lag {
                release: std::time::Duration::ZERO,
                growth: std::time::Duration::ZERO,
            },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };
        let build_wddm = |vram: u64, ram: u64, shared: u64| {
            let uuid = seismic::fixtures::rtx3090_uuid();
            let luid = [0x40, 0x60, (ram / GIB) as u8, 0, 0, 0, 0, 0];
            let mut reports =
                seismic::fixtures::windows_host(ram, seismic::fixtures::STRIX_HALO_WINDOWS_OS);
            let mut cuda = seismic::fixtures::rtx3090_cuda(uuid);
            cuda.luid = Some(luid);
            cuda.total = vram;
            cuda.max_allocation = vram;
            cuda.memory = seismic::fixtures::CudaMemory::Own {
                usable: Ok(vram),
            };
            reports.cuda.push(cuda);
            reports.vulkan.push(seismic::fixtures::vulkan(
                uuid,
                "NVIDIA GeForce RTX Discrete",
                seismic::fixtures::RTX3090_VULKAN_DRIVER,
                false,
                &[(vram, true), (shared, false)],
                seismic::fixtures::RTX4070_LAYOUT,
                seismic::fixtures::NVIDIA_VULKAN_MAX_ALLOCATION,
                Some(luid),
            ));
            reports.adapters.push(seismic::fixtures::AdapterReport {
                luid,
                dedicated: vram,
                shared,
            });
            seismic::fixtures::topology(&reports)
        };

        // 1. Static ceilings across 16 GiB / 32 GiB / 64 GiB Windows WDDM systems (CUDA & Vulkan parity).
        for (vram, ram, shared, expected_usable) in [
            (8 * GIB, 16 * GIB, 8 * GIB, 7 * GIB + 512 * MIB),
            (16 * GIB, 32 * GIB, 16 * GIB, 15 * GIB),
            (16 * GIB, 64 * GIB, 32 * GIB, 31 * GIB),
        ] {
            let topo = build_wddm(vram, ram, shared);
            for backend in [BackendName::Cuda, BackendName::Vulkan] {
                let exec = topo.executors().iter().find(|e| e.backend() == backend).unwrap();
                let dev_path = exec.paths(Contract::DeviceOnly)[0];
                let shared_path = exec.paths(Contract::Shared)[0];
                let status = seismic::Status {
                    sample: seismic::Sample {
                        taken: std::time::SystemTime::now(),
                        host: make_host(ram, ram - 2 * GIB),
                        volumes: Vec::new(),
                        executors: vec![exec.id()],
                        grants: vec![
                            (dev_path, Ok(seismic::Reported::new(vram, seismic::ReportedBy::DxgiLocalBudget))),
                            (shared_path, Ok(seismic::Reported::new(shared, seismic::ReportedBy::DxgiNonLocalBudget))),
                        ],
                        memory_limits: seismic::MemoryLimits::default(),
                    },
                    runtime: seismic::RuntimeStatus::default(),
                };
                let stable = MemoryBudget::stable(&topo, exec, &status).unwrap();
                let host = stable.host.expect("discrete GPU has split host budget");
                assert_eq!(host.capacity, expected_usable, "{backend:?} {ram}B RAM stable capacity");
                assert_eq!(host.available, expected_usable, "{backend:?} {ram}B RAM stable available");
            }
        }

        // 2. FitMode::Live takes min(OS pinned supply, live WDDM NON_LOCAL usable).
        let topo16 = build_wddm(8 * GIB, 16 * GIB, 8 * GIB);
        let cuda16 = topo16.executors().iter().find(|e| e.backend() == BackendName::Cuda).unwrap();
        let dev_path = cuda16.paths(Contract::DeviceOnly)[0];
        let shared_path = cuda16.paths(Contract::Shared)[0];
        let status_of = |free_ram: u64, live_non_local: u64| seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: make_host(16 * GIB, free_ram),
                volumes: Vec::new(),
                executors: vec![cuda16.id()],
                grants: vec![
                    (dev_path, Ok(seismic::Reported::new(7 * GIB, seismic::ReportedBy::DxgiLocalBudget))),
                    (shared_path, Ok(seismic::Reported::new(live_non_local, seismic::ReportedBy::DxgiNonLocalBudget))),
                ],
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };
        // 2a. Idle RAM (12 GiB free) > WDDM NON_LOCAL (8 GiB - 512 MiB = 7.5 GiB) -> bounded by 7.5 GiB.
        let live_idle = MemoryBudget::live_status(&topo16, cuda16, &status_of(12 * GIB, 8 * GIB)).unwrap();
        assert_eq!(live_idle.host.unwrap().available, 7 * GIB + 512 * MIB);
        // 2b. Busy RAM (5 GiB free - 2 GiB OS working-set reserve = 3 GiB) < WDDM NON_LOCAL (7.5 GiB) -> bounded by 3 GiB OS RAM.
        let live_busy_ram = MemoryBudget::live_status(&topo16, cuda16, &status_of(5 * GIB, 8 * GIB)).unwrap();
        assert_eq!(live_busy_ram.host.unwrap().available, 3 * GIB);
        // 2c. Competing GPU app shrinks live WDDM NON_LOCAL to 6 GiB -> 6 GiB - 384 MiB = 5.625 GiB.
        let live_gpu_pressure = MemoryBudget::live_status(&topo16, cuda16, &status_of(12 * GIB, 6 * GIB)).unwrap();
        assert_eq!(live_gpu_pressure.host.unwrap().available, 6 * GIB - 384 * MIB);

        // 3. MemoryBudget::live_ledger respects both static aperture cap and live host_aperture_room.
        let scope = Ledgers::new();
        let sample = Sample::scripted(scope.changes(), make_host(16 * GIB, 12 * GIB));
        let (ledgers, reading) = DeviceLedgers::discrete_in(
            &scope,
            Arc::new(LoadShape { stores: Vec::new() }),
        )
        .read_granted(
            &sample,
            DeviceGrant::Own {
                capacity: 8 * GIB,
                free: 7 * GIB,
                cache_reserve: 0,
                reserve_policy: DiscreteCacheReservePolicy::WddmLocal,
            },
        );
        let ledger_static = MemoryBudget::live_ledger(&topo16, cuda16, &reading, &ledgers, 0);
        assert_eq!(ledger_static.host.unwrap().capacity, 7 * GIB + 512 * MIB);
        assert_eq!(ledger_static.host.unwrap().available, 7 * GIB + 512 * MIB);
        let tightened_reading = reading.with_host_aperture_room(5 * GIB + 256 * MIB);
        let ledger_live = MemoryBudget::live_ledger(&topo16, cuda16, &tightened_reading, &ledgers, 0);
        assert_eq!(ledger_live.host.unwrap().available, 5 * GIB + 256 * MIB);

        // 4. Negative control: Linux CUDA discrete has no WDDM 50% aperture cap and
        //    preserves only the single-owner 2 GiB OS working-set reserve on 16 GiB RAM (14 GiB).
        let mut linux_reports = seismic::fixtures::linux_host(16 * GIB);
        let mut linux_cuda_rep = seismic::fixtures::rtx3090_cuda(seismic::fixtures::rtx3090_uuid());
        linux_cuda_rep.luid = None;
        linux_cuda_rep.total = 8 * GIB;
        linux_cuda_rep.max_allocation = 8 * GIB;
        linux_cuda_rep.memory = seismic::fixtures::CudaMemory::Own { usable: Ok(8 * GIB) };
        linux_reports.cuda.push(linux_cuda_rep);
        let linux_topo = seismic::fixtures::topology(&linux_reports);
        let linux_exec = linux_topo.executors().iter().find(|e| e.backend() == BackendName::Cuda).unwrap();
        let linux_status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: make_host(16 * GIB, 12 * GIB),
                volumes: Vec::new(),
                executors: vec![linux_exec.id()],
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };
        let linux_stable = MemoryBudget::stable(&linux_topo, linux_exec, &linux_status).unwrap();
        assert_eq!(linux_stable.host.unwrap().capacity, 14 * GIB);
        assert_eq!(linux_stable.host.unwrap().available, 14 * GIB);

        // 5. UI / hardware snapshot invariant: `Fit::store(host_ram)` and
        //    `topology.host_ram().capacity()` still report full 16 GiB System RAM
        //    even when the discrete GPU's `HostRam` access path carries an 8 GiB
        //    WDDM `DiscreteHostAperture` grant!
        let status16 = status_of(10 * GIB, 8 * GIB);
        assert_eq!(topo16.host_ram().capacity().value, 16 * GIB);
        let host_store_fit = Fit::new(&topo16, &status16)
            .store(topo16.host_ram().id())
            .expect("host store fit");
        assert_eq!(host_store_fit.capacity_bytes, 16 * GIB);
        assert_eq!(host_store_fit.headroom_bytes, 10 * GIB);
    }

    /// Issue #511: Linux discrete Vulkan (e.g. RADV RX 7900 XTX with 24 GiB VRAM,
    /// 62 GiB RAM, and a ~31 GiB GTT host-visible heap) exposes its full GTT
    /// aperture minus `vulkan_non_device_local_submit_reserve` across `stable`,
    /// `live_status`, and `live_ledger` (never clamped to POSIX `RLIMIT_MEMLOCK`
    /// 8 MiB).
    #[test]
    fn linux_discrete_vulkan_gtt_host_aperture_preserves_full_gtt_room() {
        use crate::memory::headroom::DiscreteCacheReservePolicy;
        use crate::memory::ledger::{DeviceGrant, DeviceLedgers, Ledgers, LoadShape, Sample};
        use std::sync::Arc;

        const GIB: u64 = 1 << 30;
        let vram = 24 * GIB;
        let ram = 62 * GIB;
        let gtt = 31 * GIB;
        let now = std::time::Instant::now();
        let make_host = |total: u64, free: u64| seismic::HostSample {
            at: now,
            page_bytes: 4096,
            total,
            supply: seismic::Supply {
                free_beyond_target: free as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at: now, lag: std::time::Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: None,
            psi_stall_us: None,
            lag: seismic::Lag {
                release: std::time::Duration::ZERO,
                growth: std::time::Duration::ZERO,
            },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };

        let mut reports = seismic::fixtures::linux_host(ram);
        reports.vulkan.push(seismic::fixtures::vulkan(
            seismic::fixtures::rtx3090_uuid(),
            "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            "Mesa 25.0 RADV",
            false,
            &[(vram, true), (gtt, false)],
            seismic::fixtures::RTX4070_LAYOUT,
            seismic::fixtures::NVIDIA_VULKAN_MAX_ALLOCATION,
            None,
        ));
        let topo = seismic::fixtures::topology(&reports);
        let vk = topo
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Vulkan)
            .expect("discrete Linux Vulkan executor");
        assert!(!vk.is_wddm());
        let expected_usable = seismic::discrete_host_aperture_usable(
            false,
            gtt,
            vram,
            Some(vk.limits().allocations().least),
        );
        // Reserve is only ~96 MiB (4 * 24 MiB staging/upload/cmd headroom), so usable > 30.8 GiB.
        assert!(expected_usable > 30 * GIB, "expected >30 GiB GTT usable, got {expected_usable}");

        let dev_path = vk.paths(Contract::DeviceOnly)[0];
        let shared_path = vk.paths(Contract::Shared)[0];
        let status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: make_host(ram, 48 * GIB),
                volumes: Vec::new(),
                executors: vec![vk.id()],
                grants: vec![
                    (dev_path, Ok(seismic::Reported::new(23 * GIB, seismic::ReportedBy::VulkanHeapBudget))),
                    (shared_path, Ok(seismic::Reported::new(gtt, seismic::ReportedBy::VulkanHeapBudget))),
                ],
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };

        let stable = MemoryBudget::stable(&topo, vk, &status).unwrap();
        assert_eq!(stable.host.unwrap().capacity, expected_usable);
        assert_eq!(stable.host.unwrap().available, expected_usable);

        let live_status = MemoryBudget::live_status(&topo, vk, &status).unwrap();
        assert_eq!(live_status.host.unwrap().available, expected_usable);

        let scope = Ledgers::new();
        let sample = Sample::scripted(scope.changes(), make_host(ram, 48 * GIB));
        let (ledgers, reading) = DeviceLedgers::discrete_in(
            &scope,
            Arc::new(LoadShape { stores: Vec::new() }),
        )
        .read_granted(
            &sample,
            DeviceGrant::Own {
                capacity: vram,
                free: 23 * GIB,
                cache_reserve: 0,
                reserve_policy: DiscreteCacheReservePolicy::Fixed,
            },
        );
        let reading = reading.with_host_aperture_room(expected_usable);
        let live_ledger = MemoryBudget::live_ledger(&topo, vk, &reading, &ledgers, 0);
        assert_eq!(live_ledger.host.unwrap().capacity, expected_usable);
        assert_eq!(live_ledger.host.unwrap().available, expected_usable);
    }

    #[test]
    fn memory_limits_unified_discrete_per_gpu_and_mesh_split() {
        use seismic::{MemoryLimits, PhysicalIdentity, StoreMemoryLimit};
        use std::collections::BTreeMap;

        const GIB: u64 = 1024 * 1024 * 1024;
        let make_host = |total: u64, free: u64, limit: &StoreMemoryLimit| -> seismic::HostSample {
            let mut h = crate::memory::ledger::tests::host_sample(total, free);
            let extra = limit.reserve_bytes.unwrap_or(0).min(total);
            h.total = total.saturating_sub(extra);
            h.supply.free_beyond_target = h.supply.free_beyond_target.saturating_sub(extra as i64);
            h.user_reserve = extra;
            h.user_cap = limit.max_bytes;
            h
        };

        // 1. Apple Silicon unified memory: host.max_bytes caps budget below OS wired limit,
        //    never overrides a tighter OS wired limit, and leaves topology physical RAM untouched.
        let mac_reports = seismic::fixtures::m4_pro();
        let mac_phys_ram = mac_reports.host.value;
        let mac_topo = seismic::fixtures::topology(&mac_reports);
        let mac_exec = mac_topo
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Metal)
            .unwrap();
        let mac_free = mac_phys_ram.saturating_sub(8 * GIB);

        let auto_status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: make_host(mac_phys_ram, mac_free, &StoreMemoryLimit::default()),
                volumes: Vec::new(),
                executors: vec![mac_exec.id()],
                grants: Vec::new(),
                memory_limits: MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };
        let auto_stable = MemoryBudget::stable(&mac_topo, mac_exec, &auto_status).unwrap();
        assert_eq!(mac_topo.host_ram().capacity().value, mac_phys_ram);

        let tight_cap = 20 * GIB;
        let tight_mac_limits = MemoryLimits {
            host: StoreMemoryLimit {
                max_bytes: Some(tight_cap),
                reserve_bytes: None,
            },
            ..Default::default()
        };
        let tight_mac_status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: make_host(mac_phys_ram, mac_free, &tight_mac_limits.host),
                volumes: Vec::new(),
                executors: vec![mac_exec.id()],
                grants: Vec::new(),
                memory_limits: tight_mac_limits,
            },
            runtime: seismic::RuntimeStatus::default(),
        };
        let tight_stable = MemoryBudget::stable(&mac_topo, mac_exec, &tight_mac_status).unwrap();
        let tight_live = MemoryBudget::live_status(&mac_topo, mac_exec, &tight_mac_status).unwrap();
        assert!(tight_stable.device.capacity <= tight_cap);
        assert!(tight_stable.device.capacity < auto_stable.device.capacity);
        assert!(tight_live.device.available <= tight_cap);
        assert_eq!(mac_topo.host_ram().capacity().value, mac_phys_ram);

        // User cap above OS wired ceiling never overrides OS wired ceiling.
        let loose_mac_limits = MemoryLimits {
            host: StoreMemoryLimit {
                max_bytes: Some(mac_phys_ram),
                reserve_bytes: None,
            },
            ..Default::default()
        };
        let loose_mac_status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: make_host(mac_phys_ram, mac_free, &loose_mac_limits.host),
                volumes: Vec::new(),
                executors: vec![mac_exec.id()],
                grants: Vec::new(),
                memory_limits: loose_mac_limits,
            },
            runtime: seismic::RuntimeStatus::default(),
        };
        let loose_stable = MemoryBudget::stable(&mac_topo, mac_exec, &loose_mac_status).unwrap();
        assert_eq!(loose_stable.device.capacity, auto_stable.device.capacity);

        // 2. Dual discrete GPUs: per-GPU override replaces global `vram` (never stacks)
        //    and flows directly into asymmetric `MeshBudget` shares.
        let uuid_a = [0x11u8; 16];
        let uuid_b = [0x22u8; 16];
        let mut gpu_reports = seismic::fixtures::linux_host(64 * GIB);
        let mut cuda_a = seismic::fixtures::rtx3090_cuda(uuid_a);
        cuda_a.luid = None;
        cuda_a.total = 24 * GIB;
        cuda_a.max_allocation = 24 * GIB;
        cuda_a.memory = seismic::fixtures::CudaMemory::Own { usable: Ok(24 * GIB) };
        let mut cuda_b = seismic::fixtures::rtx3090_cuda(uuid_b);
        cuda_b.luid = None;
        cuda_b.total = 24 * GIB;
        cuda_b.max_allocation = 24 * GIB;
        cuda_b.memory = seismic::fixtures::CudaMemory::Own { usable: Ok(24 * GIB) };
        gpu_reports.cuda.push(cuda_a);
        gpu_reports.cuda.push(cuda_b);
        let gpu_topo = seismic::fixtures::topology(&gpu_reports);
        let cuda_execs: Vec<_> = gpu_topo
            .executors()
            .iter()
            .filter(|e| e.backend() == BackendName::Cuda)
            .collect();
        assert_eq!(cuda_execs.len(), 2);

        let mut devices = BTreeMap::new();
        devices.insert(
            PhysicalIdentity::Uuid(uuid_a),
            StoreMemoryLimit {
                max_bytes: Some(8 * GIB),
                reserve_bytes: None,
            },
        );
        let mesh_limits = MemoryLimits {
            host: StoreMemoryLimit {
                max_bytes: Some(40 * GIB),
                reserve_bytes: None,
            },
            vram: StoreMemoryLimit {
                max_bytes: Some(16 * GIB),
                reserve_bytes: None,
            },
            devices,
        };
        let gpu_status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: make_host(64 * GIB, 56 * GIB, &mesh_limits.host),
                volumes: Vec::new(),
                executors: cuda_execs.iter().map(|e| e.id()).collect(),
                grants: Vec::new(),
                memory_limits: mesh_limits,
            },
            runtime: seismic::RuntimeStatus::default(),
        };
        let budget_a = MemoryBudget::stable(&gpu_topo, cuda_execs[0], &gpu_status).unwrap();
        let budget_b = MemoryBudget::stable(&gpu_topo, cuda_execs[1], &gpu_status).unwrap();
        assert!(budget_a.device.capacity <= 8 * GIB);
        assert!(budget_b.device.capacity <= 16 * GIB);
        assert!(budget_b.device.capacity > budget_a.device.capacity);
        assert_eq!(budget_a.host.unwrap().capacity, 40 * GIB);
        assert_eq!(budget_b.host.unwrap().capacity, 40 * GIB);

        let mesh = MeshBudget::from_budgets(vec![budget_a, budget_b]).unwrap();
        assert!(mesh.devices[1].available > mesh.devices[0].available);
        assert!(mesh.devices.iter().map(|d| d.available).sum::<u64>() <= 24 * GIB);

        // 3. `Reading::device_with_limits` preserves exact `used = total - supply`
        //    under both `reserve_bytes` and `max_bytes`.
        let raw_free = 18 * GIB;
        let physical = 24 * GIB;
        let lag = seismic::Lag {
            release: std::time::Duration::ZERO,
            growth: std::time::Duration::ZERO,
        };
        let baseline_r = crate::memory::supply::Reading::device(physical, raw_free, lag);
        let limited_r = crate::memory::supply::Reading::device_with_limits(
            physical,
            raw_free,
            lag,
            StoreMemoryLimit {
                max_bytes: Some(12 * GIB),
                reserve_bytes: Some(4 * GIB),
            },
        );
        let baseline_used = i128::from(baseline_r.total()) - baseline_r.supply().signed_total();
        let limited_used = i128::from(limited_r.total()) - limited_r.supply().signed_total();
        assert_eq!(limited_used, baseline_used);
        assert_eq!(limited_r.total(), 20 * GIB);
        assert_eq!(limited_r.capacity(), 12 * GIB);
        assert_eq!(limited_r.supply().total(), 14 * GIB);
    }

    /// Regression for #620 (Symptom A): on wired unified Metal (`HostGrant::Wired`),
    /// `MemoryBudget::stable` reserves baseline OS working-set headroom from
    /// `unified_host_ram` when `user_cap = None` (Auto) instead of crediting 100% of
    /// physical RAM, while preserving `available == capacity` (`!live_below_capacity()`)
    /// and respecting explicit `user_cap` without double-reserving.
    #[test]
    fn wired_unified_stable_budget_reserves_os_working_set_headroom_and_clamps_user_cap() {
        const GIB: u64 = 1 << 30;
        let now = std::time::Instant::now();
        let m4 = seismic::fixtures::recorded::m4_pro();
        let exec = m4
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Metal)
            .expect("M4 Pro Metal");
        let make_status = |ram: u64, user_cap: Option<u64>| seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::UNIX_EPOCH,
                host: seismic::HostSample {
                    at: now,
                    page_bytes: 16_384,
                    total: ram,
                    supply: seismic::Supply {
                        free_beyond_target: i64::try_from(ram / 2).unwrap(),
                        clean_cache: 0,
                        cold_reclaimable: 0,
                    },
                    reclaim_band: 256 << 20,
                    counted: seismic::Counted {
                        at: now,
                        lag: std::time::Duration::ZERO,
                    },
                    cold: seismic::ColdPages::default(),
                    evicted_anon: 0,
                    swap_used: 0,
                    own_reclaimed: None,
                    wired: Some(seismic::WiredFigures {
                        limit: seismic::WiredLimit::OsDefault,
                        wire_count: 0,
                        at: now,
                    }),
                    harm: None,
                    pressure: None,
                    psi_stall_us: None,
                    lag: seismic::Lag {
                        release: std::time::Duration::ZERO,
                        growth: std::time::Duration::ZERO,
                    },
                    applied_floor: 0,
                    user_reserve: 0,
                    user_cap,
                    commit_headroom: None,
                },
                volumes: Vec::new(),
                executors: vec![exec.id()],
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };

        for (ram_gb, expected_reserve_gb) in [(16u64, 2u64), (32, 4), (48, 6)] {
            let ram = ram_gb * GIB;
            let auto_budget = MemoryBudget::stable(&m4, exec, &make_status(ram, None)).unwrap();
            let ram_budget = auto_budget.unified_host_ram.expect("wired unified host ram");
            assert_eq!(ram_budget.available, (ram_gb - expected_reserve_gb) * GIB);
            assert_eq!(ram_budget.capacity, ram_budget.available);
            assert!(
                !auto_budget.live_below_capacity(),
                "FitMode::Stable must keep available == capacity"
            );

            let capped =
                MemoryBudget::stable(&m4, exec, &make_status(ram, Some(8 * GIB))).unwrap();
            let capped_ram = capped.unified_host_ram.expect("wired unified host ram");
            assert_eq!(capped_ram.available, 8 * GIB);
            assert_eq!(capped_ram.capacity, 8 * GIB);
            assert!(!capped.live_below_capacity());
            assert!(
                auto_budget.allows_startup_fallback(),
                "macOS Metal WiredUnified permits startup fallback"
            );
        }
    }

    /// Regression for #612: unwired unified APUs (`UnwiredUnified` Linux amdgpu
    /// TTM and Windows WDDM) must NEVER permit `place_whole_streamable` startup
    /// fallback above live headroom, preventing non-elastic `WholeForm::Resident`
    /// BOs from exhausting the kernel TTM ceiling instead of streaming cleanly.
    #[test]
    fn unwired_unified_apu_disables_startup_fallback() {
        const GIB: u64 = 1 << 30;
        let now = std::time::Instant::now();
        let make_status = |topo: &seismic::DeviceTopology, exec: &seismic::Executor, ram: u64| {
            let _ = topo;
            seismic::Status {
                sample: seismic::Sample {
                    taken: std::time::SystemTime::UNIX_EPOCH,
                    host: seismic::HostSample {
                        at: now,
                        page_bytes: 4096,
                        total: ram,
                        supply: seismic::Supply {
                            free_beyond_target: i64::try_from(ram / 2).unwrap(),
                            clean_cache: 0,
                            cold_reclaimable: 0,
                        },
                        reclaim_band: 256 << 20,
                        counted: seismic::Counted {
                            at: now,
                            lag: std::time::Duration::ZERO,
                        },
                        cold: seismic::ColdPages::default(),
                        evicted_anon: 0,
                        swap_used: 0,
                        own_reclaimed: None,
                        wired: None,
                        harm: None,
                        pressure: None,
                        psi_stall_us: None,
                        lag: seismic::Lag {
                            release: std::time::Duration::ZERO,
                            growth: std::time::Duration::ZERO,
                        },
                        applied_floor: 0,
                        user_reserve: 0,
                        user_cap: None,
                        commit_headroom: None,
                    },
                    volumes: Vec::new(),
                    executors: vec![exec.id()],
                    grants: Vec::new(),
                    memory_limits: seismic::MemoryLimits::default(),
                },
                runtime: seismic::RuntimeStatus::default(),
            }
        };

        for (label, topo, ram) in [
            ("strix_halo_linux", seismic::fixtures::recorded::strix_halo_linux(), 58 * GIB),
            ("radeon_780m_windows", seismic::fixtures::recorded::radeon_780m_windows(), 32 * GIB),
        ] {
            let exec = topo
                .executors()
                .iter()
                .find(|e| e.backend() == BackendName::Vulkan)
                .unwrap_or_else(|| panic!("{label} Vulkan executor"));
            let status = make_status(&topo, exec, ram);
            let live = MemoryBudget::live_status(&topo, exec, &status).unwrap();
            assert!(
                !live.allows_startup_fallback(),
                "{label} UnwiredUnified must disable startup fallback"
            );
            let mesh = MeshBudget::single(live);
            assert!(
                !mesh.primary().allows_startup_fallback(),
                "{label} MeshBudget must preserve allows_startup_fallback=false"
            );
        }
    }

    /// Issue #568: exact Windows 11 Strix Halo 96/32 asymmetric BIOS split
    /// (`heap[1] dl=true = 96 GiB`, `os_ram = 31.78 GiB`, `heap[0] dl=false = 15.89 GiB`,
    /// `--ram-max 90G`):
    /// 1. `MemoryBudget::stable` and `live_status` populate `unified_os_ram`
    ///    independently of the 90 GiB combined unified cap, rejecting excessive
    ///    host-only demands (`host > os_ram`) with `DomainRole::Staging` while
    ///    allowing large GPU allocations in `heap[1]` up to 90 GiB.
    /// 2. `MemoryBudget::live_status` sums `dedicated_free` ONLY over
    ///    `StoreKind::DeviceMemory(_)` paths (never double-counting `heap[0]`
    ///    onto `status.sample.host`).
    /// 3. `MemoryBudget::live_status` respects tight Windows `commit_headroom`
    ///    and rejects host-only demands when Windows OS RAM is nearly full even
    ///    with a 300 GB pagefile and 60 GiB free on `heap[1]`.
    #[test]
    fn strix_halo_96_32_asymmetric_bios_split_enforces_os_ram_and_commit_without_heap0_double_count() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let os_ram = 34_118_959_104u64; // ~31.78 GiB
        let heap0_size = 17_059_479_552u64; // ~15.89 GiB (dl=false, WDDM shared)
        let heap1_size = 103_079_215_104u64; // 96.00 GiB (dl=true, BIOS dedicated)
        let heap0_budget = 16_206_505_984u64; // ~15.09 GiB (95%)
        let heap1_budget = 97_925_251_072u64; // ~91.20 GiB (95%)

        let mut reports = seismic::fixtures::strix_halo_windows();
        reports.host.value = os_ram;
        reports.adapters[0].dedicated = heap1_size;
        reports.adapters[0].shared = heap0_size;
        reports.vulkan[0].memory.heaps[0].bytes = heap0_size;
        reports.vulkan[0].memory.heaps[1].bytes = heap1_size;
        let topo = seismic::fixtures::topology(&reports);
        let exec = topo
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Vulkan)
            .expect("Strix Halo Windows Vulkan executor");

        let now = std::time::Instant::now();
        let make_status = |os_free: u64, commit: u64, heap1_left: u64, heap0_left: u64| {
            let mut grants = Vec::new();
            for &path_id in exec.paths(Contract::DeviceOnly) {
                if let Some(path) = topo.access_path(path_id) {
                    if let Some(store) = topo.store(path.store()) {
                        let left = match store.kind() {
                            seismic::StoreKind::DeviceMemory(_) => heap1_left,
                            seismic::StoreKind::HostRam => heap0_left,
                            _ => continue,
                        };
                        grants.push((
                            path_id,
                            Ok(seismic::Reported::new(left, seismic::ReportedBy::VulkanHeapBudget)),
                        ));
                    }
                }
            }
            let mut memory_limits = seismic::MemoryLimits::default();
            memory_limits.host.max_bytes = Some(90 * GIB);
            seismic::Status {
                sample: seismic::Sample {
                    taken: std::time::SystemTime::UNIX_EPOCH,
                    host: seismic::HostSample {
                        at: now,
                        page_bytes: 4096,
                        total: os_ram,
                        supply: seismic::Supply {
                            free_beyond_target: os_free as i64,
                            clean_cache: 0,
                            cold_reclaimable: 0,
                        },
                        reclaim_band: 0,
                        counted: seismic::Counted {
                            at: now,
                            lag: std::time::Duration::ZERO,
                        },
                        cold: seismic::ColdPages::default(),
                        evicted_anon: 0,
                        swap_used: 0,
                        own_reclaimed: None,
                        wired: None,
                        harm: None,
                        pressure: Some(seismic::PressureLevel::Normal),
                        psi_stall_us: None,
                        lag: seismic::Lag {
                            release: std::time::Duration::ZERO,
                            growth: std::time::Duration::ZERO,
                        },
                        applied_floor: 0,
                        user_reserve: 0,
                        user_cap: Some(90 * GIB),
                        commit_headroom: Some(commit),
                    },
                    volumes: Vec::new(),
                    executors: vec![exec.id()],
                    grants,
                    memory_limits,
                },
                runtime: seismic::RuntimeStatus::default(),
            }
        };

        // 1. Static budget: device allows up to 90 GiB (`--ram-max 90G`), while
        //    `unified_os_ram` caps host-only bytes at static_os_ram_usable(31.78 GiB).
        let healthy_status = make_status(20 * GIB, 200 * GIB, heap1_budget, heap0_budget);
        let stable = MemoryBudget::stable(&topo, exec, &healthy_status).unwrap();
        assert_eq!(stable.device.capacity, 90 * GIB);
        let os_stable = stable
            .unified_os_ram
            .expect("asymmetric BIOS-split UMA must track unified_os_ram separately");
        assert!(
            os_stable.capacity < os_ram && os_stable.capacity > 25 * GIB,
            "expected static OS RAM usable ~27.8 GiB, got {}",
            os_stable.capacity
        );
        // Normal model (80 GiB GPU + 2 GiB host) fits cleanly.
        let fits_normal = stable.fit_demands(StoreDemands::Unified {
            device: 80 * GIB,
            host: 2 * GIB,
        });
        assert_eq!(fits_normal.short, None);
        // Host-heavy demand (40 GiB GPU + 35 GiB host = 75 GiB <= 90 GiB total)
        // MUST fail because 35 GiB host cannot fit in 31.78 GiB Windows OS RAM.
        let host_overflow = stable.fit_demands(StoreDemands::Unified {
            device: 40 * GIB,
            host: 35 * GIB,
        });
        assert!(host_overflow.short.is_some());
        assert_eq!(host_overflow.limiting, Some(DomainRole::Staging));
        assert!(!stable.fits_demands_capacity(StoreDemands::Unified {
            device: 40 * GIB,
            host: 35 * GIB,
        }));

        // 2. Live status: when heap[1] has only 31.2 GiB left (60 GiB occupied)
        //    and heap[0] has 15.1 GiB left, `dedicated_free` must NOT double-count
        //    heap[0] onto `os_free` (10 GiB).
        let partial_status = make_status(10 * GIB, 200 * GIB, 31 * GIB, heap0_budget);
        let partial_live = MemoryBudget::live_status(&topo, exec, &partial_status).unwrap();
        assert!(
            partial_live.device.available <= 41 * GIB,
            "live_status must not double-count heap[0] (15.1 GiB) into dedicated_free: got {} bytes",
            partial_live.device.available
        );

        // 3. Live status with tight Windows commit headroom (50 GiB): must cap
        //    device.available below 50 GiB rather than advertising 90 GiB.
        let tight_commit_status = make_status(20 * GIB, 50 * GIB, heap1_budget, heap0_budget);
        let tight_commit_live = MemoryBudget::live_status(&topo, exec, &tight_commit_status).unwrap();
        assert!(
            tight_commit_live.device.available <= 50 * GIB,
            "tight Windows commit headroom (50 GiB) must cap live device budget, got {}",
            tight_commit_live.device.available
        );

        // 4. Live status with nearly full Windows OS RAM (128 MiB free) even with
        //    a 300 GB pagefile (200 GiB commit) and 60 GiB free on heap[1]:
        //    host-only demand of 512 MiB is rejected cleanly before OOM.
        let starved_os_status = make_status(128 * MIB, 200 * GIB, 60 * GIB, heap0_budget);
        let starved_os_live = MemoryBudget::live_status(&topo, exec, &starved_os_status).unwrap();
        assert_eq!(starved_os_live.unified_os_ram.unwrap().available, 128 * MIB);
        let rejected = starved_os_live.fit_demands(StoreDemands::Unified {
            device: 20 * GIB,
            host: 512 * MIB,
        });
        assert!(rejected.short.is_some());
        assert_eq!(rejected.limiting, Some(DomainRole::Staging));
    }

    /// Regression for issue #822: on a 125 GiB Linux discrete CUDA host,
    /// `MemoryBudget::stable` and `MemoryBudget::live_status` preserve the
    /// single-owner 8 GiB OS working-set reserve in Automatic mode (leaving
    /// `117 GiB` static capacity and `free - 8 GiB - reclaim_band` live), and
    /// compose cleanly with `--ram-reserve 24GB` with zero double-counting.
    #[test]
    fn discrete_cuda_125g_host_budget_leaves_8g_and_avoids_double_counting_ram_reserve() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const TOTAL: u64 = 125 * GIB;
        const FLOOR: u64 = 2 * GIB;
        const BAND: u64 = 128 * MIB;
        const FREE: u64 = 100 * GIB;

        let mut reports = seismic::fixtures::linux_host(TOTAL);
        reports.cuda.push(seismic::fixtures::rtx3090_cuda(
            seismic::fixtures::rtx3090_uuid(),
        ));
        let topo = seismic::fixtures::topology(&reports);
        let cuda = topo
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Cuda)
            .expect("discrete Linux CUDA executor");

        let now = std::time::Instant::now();
        let make_status = |applied_floor: u64, user_reserve: u64| seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::UNIX_EPOCH,
                host: seismic::HostSample {
                    at: now,
                    page_bytes: 4096,
                    total: TOTAL - user_reserve,
                    supply: seismic::Supply {
                        free_beyond_target: (FREE - applied_floor - user_reserve) as i64,
                        clean_cache: 0,
                        cold_reclaimable: 4 * GIB,
                    },
                    reclaim_band: BAND,
                    counted: seismic::Counted {
                        at: now,
                        lag: std::time::Duration::ZERO,
                    },
                    cold: seismic::ColdPages::default(),
                    evicted_anon: 0,
                    swap_used: 0,
                    own_reclaimed: None,
                    wired: None,
                    harm: None,
                    pressure: Some(seismic::PressureLevel::Normal),
                    psi_stall_us: None,
                    lag: seismic::Lag {
                        release: std::time::Duration::ZERO,
                        growth: std::time::Duration::ZERO,
                    },
                    applied_floor,
                    user_reserve,
                    user_cap: None,
                    commit_headroom: None,
                },
                volumes: Vec::new(),
                executors: vec![cuda.id()],
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };

        // 1. Automatic mode (2 GiB oom_floor + 6 GiB remaining pinned OS reserve = 8 GiB):
        let auto_status = make_status(FLOOR, 0);
        let auto_stable = MemoryBudget::stable(&topo, cuda, &auto_status).unwrap();
        let auto_live = MemoryBudget::live_status(&topo, cuda, &auto_status).unwrap();
        assert_eq!(auto_stable.host.unwrap().capacity, TOTAL - 8 * GIB);
        assert_eq!(auto_stable.host.unwrap().available, TOTAL - 8 * GIB);
        assert_eq!(
            auto_live.host.unwrap().available,
            FREE - 8 * GIB - BAND,
            "automatic 125 GiB live host budget must preserve 8 GiB + reclaim_band"
        );

        // 2. Explicit `--ram-reserve 24GB` (2 GiB floor + 22 GiB user_reserve = 24 GiB):
        //    zero double-counting of either floor or pinned OS reserve!
        let reserved_status = make_status(FLOOR, 22 * GIB);
        let reserved_stable = MemoryBudget::stable(&topo, cuda, &reserved_status).unwrap();
        let reserved_live = MemoryBudget::live_status(&topo, cuda, &reserved_status).unwrap();
        assert_eq!(reserved_stable.host.unwrap().capacity, TOTAL - 22 * GIB);
        assert_eq!(
            reserved_live.host.unwrap().available,
            FREE - 24 * GIB - BAND,
            "--ram-reserve 24GB must leave exact 24 GiB + reclaim_band with zero double-count"
        );
    }

    /// Regression for #954 (Windows 11 Arc A750 8 GB VRAM / 16 GB RAM) and
    /// #961 §6.7 (`@tomzhi` 32 GB Arc B370 `--ram-max 16G`):
    /// 1. On Windows WDDM discrete GPUs (`commit_headroom: Some(...)`),
    ///    `MemoryBudget::live_status` must NOT deduct Linux's 2-8 GiB
    ///    `remaining_pinned_os_reserve` on top of `wddm_non_local_reserve`.
    /// 2. On `UnwiredUnified` with an explicit `user_cap` (`--ram-max`),
    ///    `MemoryBudget::for_elastic_bank` reserves `cache_reserve` below
    ///    `user_cap` itself rather than packing the elastic bank to 100% of cap.
    #[test]
    fn windows_wddm_discrete_skips_linux_pinned_reserve_and_unwired_user_cap_reserves_bank_headroom() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let now = std::time::Instant::now();

        // 1. #954: Windows 11 16 GiB RAM + 8 GiB Arc A750 (8 GiB WDDM shared aperture,
        //    commit_headroom = Some(48.7 GB), windows_floor = 128 MiB).
        let uuid = seismic::fixtures::rtx3090_uuid();
        let luid = [0xA7, 0x50, 0, 0, 0, 0, 0, 0];
        let mut reports =
            seismic::fixtures::windows_host(16 * GIB, seismic::fixtures::STRIX_HALO_WINDOWS_OS);
        reports.vulkan.push(seismic::fixtures::vulkan(
            uuid,
            "Intel(R) Arc(TM) A750 Graphics",
            "Vulkan 1.4.300 (Intel 32.0.101.9261)",
            false,
            &[(8 * GIB, true), (8 * GIB, false)],
            seismic::fixtures::RTX4070_LAYOUT,
            4 * GIB,
            Some(luid),
        ));
        reports.adapters.push(seismic::fixtures::AdapterReport {
            luid,
            dedicated: 8 * GIB,
            shared: 8 * GIB,
        });
        let topo = seismic::fixtures::topology(&reports);
        let vk = topo
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Vulkan)
            .unwrap();
        let dev_path = vk.paths(Contract::DeviceOnly)[0];
        let shared_path = vk.paths(Contract::Shared)[0];
        let win_status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::UNIX_EPOCH,
                host: seismic::HostSample {
                    at: now,
                    page_bytes: 4096,
                    total: 16 * GIB,
                    supply: seismic::Supply {
                        free_beyond_target: -(120 * MIB as i64),
                        clean_cache: 5 * GIB + 120 * MIB,
                        cold_reclaimable: 0,
                    },
                    reclaim_band: 0,
                    counted: seismic::Counted { at: now, lag: std::time::Duration::ZERO },
                    cold: seismic::ColdPages::default(),
                    evicted_anon: 0,
                    swap_used: 0,
                    own_reclaimed: None,
                    wired: None,
                    harm: None,
                    pressure: Some(seismic::PressureLevel::Normal),
                    psi_stall_us: None,
                    lag: seismic::Lag {
                        release: std::time::Duration::ZERO,
                        growth: std::time::Duration::ZERO,
                    },
                    applied_floor: 128 * MIB,
                    user_reserve: 0,
                    user_cap: None,
                    commit_headroom: Some(48_727_157_376),
                },
                volumes: Vec::new(),
                executors: vec![vk.id()],
                grants: vec![
                    (dev_path, Ok(seismic::Reported::new(7 * GIB, seismic::ReportedBy::DxgiLocalBudget))),
                    (shared_path, Ok(seismic::Reported::new(8 * GIB, seismic::ReportedBy::DxgiNonLocalBudget))),
                ],
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };
        let live = MemoryBudget::live_status(&topo, vk, &win_status).unwrap();
        // Immediate supply is 5 GiB (< 7.5 GiB WDDM aperture). Must get full 5 GiB,
        // NOT `5 GiB - 1.88 GiB` from Linux's `remaining_pinned_os_reserve`.
        assert_eq!(live.host.unwrap().available, 5 * GIB);

        // 2. #961 §6.7: Unwired unified 32 GiB APU with `--ram-max 16G`.
        let uma_topo = seismic::fixtures::topology(&seismic::fixtures::strix_halo_windows());
        let uma_vk = uma_topo
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Vulkan)
            .unwrap();
        let mut limits = seismic::MemoryLimits::default();
        limits.host.max_bytes = Some(16 * GIB);
        let uma_status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::UNIX_EPOCH,
                host: seismic::HostSample {
                    at: now,
                    page_bytes: 4096,
                    total: 32 * GIB,
                    supply: seismic::Supply {
                        free_beyond_target: (24 * GIB) as i64,
                        clean_cache: 0,
                        cold_reclaimable: 0,
                    },
                    reclaim_band: 0,
                    counted: seismic::Counted { at: now, lag: std::time::Duration::ZERO },
                    cold: seismic::ColdPages::default(),
                    evicted_anon: 0,
                    swap_used: 0,
                    own_reclaimed: None,
                    wired: None,
                    harm: None,
                    pressure: Some(seismic::PressureLevel::Normal),
                    psi_stall_us: None,
                    lag: seismic::Lag {
                        release: std::time::Duration::ZERO,
                        growth: std::time::Duration::ZERO,
                    },
                    applied_floor: 256 * MIB,
                    user_reserve: 0,
                    user_cap: Some(16 * GIB),
                    commit_headroom: Some(60 * GIB),
                },
                volumes: Vec::new(),
                executors: vec![uma_vk.id()],
                grants: Vec::new(),
                memory_limits: limits,
            },
            runtime: seismic::RuntimeStatus::default(),
        };
        let uma_stable = MemoryBudget::stable(&uma_topo, uma_vk, &uma_status).unwrap();
        assert_eq!(uma_stable.device.capacity, 16 * GIB);
        assert_eq!(uma_stable.device.available, 16 * GIB);
        let uma_bank = uma_stable.for_elastic_bank();
        assert!(
            uma_bank.device.available < 16 * GIB,
            "UnwiredUnified for_elastic_bank under --ram-max 16G must reserve cache_reserve below 16 GiB, got {}",
            uma_bank.device.available
        );
    }

    /// Regression for GitHub Issue #986:
    /// 1. WSL2 RTX 5070 Ti (`17,066,360,832 B`, `cuda.luid = Some(...)`,
    ///    `reports.adapters = []`): not misclassified as WDDM (`!is_wddm()`),
    ///    uses `DiscreteCacheReservePolicy::Fixed`, retains full
    ///    `17,066,360,832 B` static capacity, and keeps `#982`'s `vram / 32`
    ///    elastic headroom.
    /// 2. Native Win11 WDDM RTX 5060 Ti (`16,829,644,800 B`, matched
    ///    `AdapterReport`): `is_wddm()`, preserves full `16,829,644,800 B`
    ///    static capacity (no fabricated `vram / 8` haircut), enforces real
    ///    live `DxgiLocalBudget` (passes when idle DXGI allows, reports
    ///    `live_below_capacity() == true` when depressed, recovers immediately
    ///    per `#382`), and shifts static/live cleanly under `--vram-reserve`.
    /// 3. Tight WDDM (`w11-v710` `9,126,805,504 B` Vulkan, live
    ///    `8,060,000,000 B`): `live_status` cleanly blocks `8,083,705,280 B`
    ///    before allocation with `live_below_capacity() == true`.
    #[test]
    fn issue_986_wsl2_and_native_wddm_preserve_physical_static_vram_and_enforce_live_budget() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let now = std::time::Instant::now();
        let make_host = |ram: u64| seismic::HostSample {
            at: now,
            page_bytes: 4096,
            total: ram,
            supply: seismic::Supply {
                free_beyond_target: ram as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at: now, lag: std::time::Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: None,
            psi_stall_us: None,
            lag: seismic::Lag {
                release: std::time::Duration::ZERO,
                growth: std::time::Duration::ZERO,
            },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };

        // 1. WSL2 RTX 5070 Ti: cuDeviceGetLuid returns Some(luid), but Linux
        //    discovery has no Windows DXGI adapters (`reports.adapters` empty).
        let wsl2_vram: u64 = 17_066_360_832;
        let wsl2_uuid = seismic::fixtures::rtx3090_uuid();
        let wsl2_luid = [0x50, 0x70, 0x74, 0x69, 0, 0, 0, 0];
        let mut wsl2_reports = seismic::fixtures::linux_host(64 * GIB);
        let mut wsl2_cuda_rep = seismic::fixtures::rtx3090_cuda(wsl2_uuid);
        wsl2_cuda_rep.luid = Some(wsl2_luid);
        wsl2_cuda_rep.total = wsl2_vram;
        wsl2_cuda_rep.max_allocation = wsl2_vram;
        wsl2_cuda_rep.memory = seismic::fixtures::CudaMemory::Own {
            usable: Ok(wsl2_vram),
        };
        wsl2_reports.cuda.push(wsl2_cuda_rep);
        assert!(wsl2_reports.adapters.is_empty());

        let wsl2_topo = seismic::fixtures::topology(&wsl2_reports);
        let wsl2_cuda = wsl2_topo
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Cuda)
            .expect("WSL2 CUDA executor");
        assert!(
            !wsl2_cuda.is_wddm(),
            "WSL2 CUDA with LUID and no DXGI adapters must not be classified as native DXGI WDDM (#986)"
        );
        assert!(
            wsl2_cuda.uses_wddm_scheduler(),
            "WSL2 CUDA with LUID still runs under Windows WDDM VidSch (#1034)"
        );
        assert_eq!(
            crate::memory::headroom::DiscreteCacheReservePolicy::for_discrete_executor(wsl2_cuda),
            crate::memory::headroom::DiscreteCacheReservePolicy::Fixed,
        );
        let wsl2_status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: make_host(64 * GIB),
                volumes: Vec::new(),
                executors: vec![wsl2_cuda.id()],
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus::default(),
        };
        let expected_wsl2_elastic =
            crate::memory::headroom::discrete_fixed_elastic_headroom(wsl2_vram);
        assert_eq!(expected_wsl2_elastic, wsl2_vram / 32);
        let wsl2_stable = MemoryBudget::stable(&wsl2_topo, wsl2_cuda, &wsl2_status).unwrap();
        assert_eq!(wsl2_stable.device.capacity, wsl2_vram);
        assert_eq!(wsl2_stable.device.available, wsl2_vram);
        assert_eq!(wsl2_stable.elastic_bank_reserve_bytes(), expected_wsl2_elastic);
        assert_eq!(
            wsl2_stable.for_elastic_bank().device.available,
            wsl2_vram - expected_wsl2_elastic
        );
        let wsl2_live = MemoryBudget::live_status(&wsl2_topo, wsl2_cuda, &wsl2_status).unwrap();
        assert_eq!(wsl2_live.device.capacity, wsl2_vram);
        assert_eq!(wsl2_live.device.available, wsl2_vram);
        assert_eq!(wsl2_live.elastic_bank_reserve_bytes(), expected_wsl2_elastic);
        assert!(!wsl2_live.live_below_capacity());

        // Helper for native Windows 11 WDDM discrete GPUs (matched DXGI adapter).
        let build_wddm = |vram: u64, ram: u64, shared: u64| {
            let uuid = seismic::fixtures::rtx3090_uuid();
            let luid = [0x41, 0x62, (vram / GIB) as u8, 0, 0, 0, 0, 0];
            let mut reports =
                seismic::fixtures::windows_host(ram, seismic::fixtures::STRIX_HALO_WINDOWS_OS);
            let mut cuda = seismic::fixtures::rtx3090_cuda(uuid);
            cuda.luid = Some(luid);
            cuda.total = vram;
            cuda.max_allocation = vram;
            cuda.memory = seismic::fixtures::CudaMemory::Own { usable: Ok(vram) };
            reports.cuda.push(cuda);
            reports.vulkan.push(seismic::fixtures::vulkan(
                uuid,
                "Windows Discrete WDDM GPU",
                seismic::fixtures::RTX3090_VULKAN_DRIVER,
                false,
                &[(vram, true), (shared, false)],
                seismic::fixtures::RTX4070_LAYOUT,
                seismic::fixtures::NVIDIA_VULKAN_MAX_ALLOCATION,
                Some(luid),
            ));
            reports.adapters.push(seismic::fixtures::AdapterReport {
                luid,
                dedicated: vram,
                shared,
            });
            seismic::fixtures::topology(&reports)
        };
        let status_for = |exec: &Executor,
                          ram: u64,
                          live_local: u64,
                          shared: u64,
                          vram_reserve: Option<u64>| {
            let dev_path = exec.paths(Contract::DeviceOnly)[0];
            let shared_path = exec.paths(Contract::Shared)[0];
            let mut memory_limits = seismic::MemoryLimits::default();
            memory_limits.vram.reserve_bytes = vram_reserve;
            seismic::Status {
                sample: seismic::Sample {
                    taken: std::time::SystemTime::now(),
                    host: make_host(ram),
                    volumes: Vec::new(),
                    executors: vec![exec.id()],
                    grants: vec![
                        (
                            dev_path,
                            Ok(seismic::Reported::new(
                                live_local,
                                seismic::ReportedBy::DxgiLocalBudget,
                            )),
                        ),
                        (
                            shared_path,
                            Ok(seismic::Reported::new(
                                shared,
                                seismic::ReportedBy::DxgiNonLocalBudget,
                            )),
                        ),
                    ],
                    memory_limits,
                },
                runtime: seismic::RuntimeStatus::default(),
            }
        };

        // 2. Native Win11 WDDM RTX 5060 Ti (16,829,644,800 B, matched AdapterReport):
        //    `is_wddm()`, static capacity == physical usable VRAM (no vram/8 haircut),
        //    live enforces real DxgiLocalBudget, recovers immediately (#382), and
        //    `--vram-reserve` shifts static/live linearly without double-subtraction.
        let rtx5060ti_vram: u64 = 16_829_644_800;
        let rtx5060ti_idle_dxgi: u64 = 15_700_000_000;
        let rtx5060ti_depressed_dxgi: u64 = 12_000_000_000;
        let workload_15_4g = StoreDemands::Split {
            device: 15_400_000_000,
            host: 1 * GIB,
        };
        let topo_5060ti = build_wddm(rtx5060ti_vram, 64 * GIB, 32 * GIB);
        let cuda_5060ti = topo_5060ti
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Cuda)
            .expect("Win11 WDDM CUDA executor");
        assert!(cuda_5060ti.is_wddm());
        assert!(cuda_5060ti.uses_wddm_scheduler());
        assert_eq!(
            crate::memory::headroom::DiscreteCacheReservePolicy::for_discrete_executor(cuda_5060ti),
            crate::memory::headroom::DiscreteCacheReservePolicy::WddmLocal,
        );

        let depressed_status = status_for(
            cuda_5060ti,
            64 * GIB,
            rtx5060ti_depressed_dxgi,
            32 * GIB,
            None,
        );
        let stable_5060ti =
            MemoryBudget::stable(&topo_5060ti, cuda_5060ti, &depressed_status).unwrap();
        assert_eq!(stable_5060ti.device.capacity, rtx5060ti_vram);
        assert_eq!(stable_5060ti.device.available, rtx5060ti_vram);
        assert!(!stable_5060ti.live_below_capacity());
        assert!(
            stable_5060ti.fit_demands(workload_15_4g).short.is_none(),
            "15.4 GB workload must pass static fit on 16.83 GB WDDM RTX 5060 Ti"
        );
        assert_eq!(
            stable_5060ti.for_elastic_bank().device.available,
            rtx5060ti_vram - crate::memory::supply::wddm_local_cache_reserve(rtx5060ti_vram),
        );

        let live_depressed =
            MemoryBudget::live_status(&topo_5060ti, cuda_5060ti, &depressed_status).unwrap();
        let expected_depressed_safe = rtx5060ti_depressed_dxgi
            - crate::memory::supply::wddm_local_resident_reserve(rtx5060ti_depressed_dxgi);
        assert_eq!(live_depressed.device.capacity, rtx5060ti_vram);
        assert_eq!(live_depressed.device.available, expected_depressed_safe);
        assert!(live_depressed.live_below_capacity());
        assert!(
            live_depressed.fit_demands(workload_15_4g).short.is_some(),
            "depressed live DXGI budget must block 15.4 GB workload"
        );

        // Immediate recovery when DXGI returns to idle (#382), while enforcing
        // `wddm_local_resident_reserve` (512 MiB) on live resident admission so
        // 15.4 GB (leaving only 300 MB below 15.7 GB DXGI.Budget) does not spill
        // into Shared GPU Memory, whereas 14.2 GB fits cleanly.
        let idle_status = status_for(cuda_5060ti, 64 * GIB, rtx5060ti_idle_dxgi, 32 * GIB, None);
        let live_idle = MemoryBudget::live_status(&topo_5060ti, cuda_5060ti, &idle_status).unwrap();
        let expected_idle_safe = rtx5060ti_idle_dxgi
            - crate::memory::supply::wddm_local_resident_reserve(rtx5060ti_idle_dxgi);
        assert_eq!(live_idle.device.capacity, rtx5060ti_vram);
        assert_eq!(live_idle.device.available, expected_idle_safe);
        assert!(live_idle.live_below_capacity());
        let workload_14_2g = StoreDemands::Split {
            device: 14_200_000_000,
            host: GIB,
        };
        assert!(
            live_idle.fit_demands(workload_14_2g).short.is_none(),
            "idle live DXGI safe budget (~15.16 GB) must admit 14.2 GB workload immediately after dip recovers"
        );
        assert!(
            live_idle.fit_demands(workload_15_4g).short.is_some(),
            "idle live DXGI safe budget (~15.16 GB) must block 15.4 GB workload to preserve 512 MiB WDDM VidMm reserve"
        );

        // `--vram-reserve` shifts static linearly and live with WDDM resident reserve.
        for reserve in [512 * MIB, 3 * GIB] {
            let res_status = status_for(
                cuda_5060ti,
                64 * GIB,
                rtx5060ti_idle_dxgi,
                32 * GIB,
                Some(reserve),
            );
            let res_stable = MemoryBudget::stable(&topo_5060ti, cuda_5060ti, &res_status).unwrap();
            let res_live =
                MemoryBudget::live_status(&topo_5060ti, cuda_5060ti, &res_status).unwrap();
            let shifted_idle = rtx5060ti_idle_dxgi - reserve;
            assert_eq!(res_stable.device.capacity, rtx5060ti_vram - reserve);
            assert_eq!(res_stable.device.available, rtx5060ti_vram - reserve);
            assert_eq!(res_live.device.capacity, rtx5060ti_vram - reserve);
            assert_eq!(
                res_live.device.available,
                shifted_idle - crate::memory::supply::wddm_local_resident_reserve(shifted_idle)
            );
        }

        // `--vram-max` below `expected_idle_safe` bounds live resident and
        // elastic budgets directly without subtracting a second 1 GiB reserve.
        let mut capped_status = idle_status.clone();
        capped_status.sample.memory_limits.vram.max_bytes = Some(10 * GIB);
        let capped_live =
            MemoryBudget::live_status(&topo_5060ti, cuda_5060ti, &capped_status).unwrap();
        assert_eq!(capped_live.device.capacity, 10 * GIB);
        assert_eq!(capped_live.device.available, 10 * GIB);
        assert_eq!(capped_live.for_elastic_bank().device.available, 10 * GIB);

        // 3. Tight WDDM (`w11-v710`: 9,126,805,504 B Vulkan, live 8,060,000,000 B):
        //    `live_status` cleanly blocks 8,083,705,280 B before allocation with
        //    `live_below_capacity() == true`.
        let v710_vram: u64 = 9_126_805_504;
        let v710_live_budget: u64 = 8_060_000_000;
        let v710_live_safe: u64 =
            v710_live_budget - crate::memory::supply::wddm_local_resident_reserve(v710_live_budget);
        let v710_demand_bytes: u64 = 8_083_705_280;
        let topo_v710 = build_wddm(v710_vram, 32 * GIB, 16 * GIB);
        let vk_v710 = topo_v710
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Vulkan)
            .expect("w11-v710 Vulkan executor");
        assert!(vk_v710.is_wddm());
        assert!(vk_v710.uses_wddm_scheduler());
        let v710_status = status_for(vk_v710, 32 * GIB, v710_live_budget, 16 * GIB, None);
        let stable_v710 = MemoryBudget::stable(&topo_v710, vk_v710, &v710_status).unwrap();
        assert_eq!(stable_v710.device.capacity, v710_vram);
        let live_v710 = MemoryBudget::live_status(&topo_v710, vk_v710, &v710_status).unwrap();
        assert_eq!(live_v710.device.capacity, v710_vram);
        assert_eq!(live_v710.device.available, v710_live_safe);
        assert!(live_v710.live_below_capacity());
        let v710_fit = live_v710.fit_demands(StoreDemands::Split {
            device: v710_demand_bytes,
            host: 1 * GIB,
        });
        assert_eq!(
            v710_fit.short.map(NonZeroU64::get),
            Some(v710_demand_bytes - v710_live_safe),
            "w11-v710 live_status must block 8,083,705,280 B against safe live WDDM budget before allocation"
        );
        assert_eq!(v710_fit.limiting, Some(DomainRole::Allocation));
    }

    /// Regression for GitHub Issue #982:
    /// On a 12 GiB Linux discrete CUDA GPU (`DiscreteCacheReservePolicy::Fixed`),
    /// `--vram-reserve 1500M` and `--vram-reserve 3G` must keep the full 384 MiB
    /// `elastic_bank_reserve_bytes()` below `device.available` in both static and
    /// live status budgets (matching `Estimate::bank_budget()`).
    #[test]
    fn issue_982_linux_discrete_cuda_vram_reserve_preserves_384_mib_elastic_reserve() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const VRAM_12G: u64 = 12 * GIB;
        const EXPECTED_384M: u64 = 384 * MIB;

        let mut reports = seismic::fixtures::rtx3090();
        reports.vulkan.clear();
        reports.cuda[0].luid = None;
        reports.cuda[0].total = VRAM_12G;
        reports.cuda[0].max_allocation = VRAM_12G;
        reports.cuda[0].memory = seismic::fixtures::CudaMemory::Own { usable: Ok(VRAM_12G) };
        let topology = seismic::fixtures::topology(&reports);
        let cuda = topology
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Cuda)
            .expect("12 GiB Linux CUDA executor");
        assert!(!cuda.is_wddm());
        assert!(!cuda.uses_wddm_scheduler());
        let dev_path = cuda.paths(Contract::DeviceOnly)[0];

        let now = std::time::Instant::now();
        let make_host = |ram: u64| seismic::HostSample {
            at: now,
            page_bytes: 4096,
            total: ram,
            supply: seismic::Supply {
                free_beyond_target: (ram - 2 * GIB) as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at: now, lag: std::time::Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: None,
            psi_stall_us: None,
            lag: seismic::Lag {
                release: std::time::Duration::ZERO,
                growth: std::time::Duration::ZERO,
            },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };

        for reserve_bytes in [1500 * MIB, 3 * GIB] {
            let mut memory_limits = seismic::MemoryLimits::default();
            memory_limits.vram.reserve_bytes = Some(reserve_bytes);
            let status = seismic::Status {
                sample: seismic::Sample {
                    taken: std::time::SystemTime::now(),
                    host: make_host(32 * GIB),
                    volumes: Vec::new(),
                    executors: vec![cuda.id()],
                    grants: Vec::new(),
                    memory_limits,
                },
                runtime: seismic::RuntimeStatus {
                    grants: vec![(
                        dev_path,
                        Ok(seismic::Reported::new(VRAM_12G, seismic::ReportedBy::CudaFree)),
                    )],
                },
            };
            let expected_usable = VRAM_12G - reserve_bytes;
            let stable = MemoryBudget::stable(&topology, cuda, &status).unwrap();
            assert_eq!(stable.device.available, expected_usable);
            assert_eq!(
                stable.elastic_bank_reserve_bytes(),
                EXPECTED_384M,
                "stable elastic_bank_reserve_bytes under --vram-reserve={} MiB must stay 384 MiB",
                reserve_bytes / MIB
            );
            assert_eq!(
                stable.for_elastic_bank().device.available,
                expected_usable - EXPECTED_384M
            );

            let live = MemoryBudget::live_status(&topology, cuda, &status).unwrap();
            assert_eq!(live.device.available, expected_usable);
            assert_eq!(
                live.elastic_bank_reserve_bytes(),
                EXPECTED_384M,
                "live_status elastic_bank_reserve_bytes under --vram-reserve={} MiB must stay 384 MiB",
                reserve_bytes / MIB
            );
            assert_eq!(
                live.for_elastic_bank().device.available,
                expected_usable - EXPECTED_384M
            );
        }
    }
}
