//! Convert one reconciled driver and host sample into store readings and
//! update the constraint ceilings of the same ledger scope.

use super::{DeviceInner, DeviceSample, accounts::StoreAccount};
use seismic_memory::ledger::{
    DiscreteCacheReservePolicy, Ledger, Reading, StoreEstimate, StoreSnapshot,
    discrete_cuda_elastic_headroom, discrete_device_cache_reserve, wddm_local_cache_reserve,
};
use seismic_memory::{HostSample, Lag};
use seismic_topology::{
    BackendName, ConstraintId, Contract, DeviceTopology, Executor, GrantKind, StoreIdentity,
    StoreKind,
};
use std::time::Duration;

impl DeviceInner {
    /// Identity chosen by the actual allocator when opening this device.
    pub fn placed_store(&self, contract: Contract) -> StoreIdentity {
        self.memory.store(contract).identity().clone()
    }
}

/// One reconciled reading, before any embedder-specific valuation.
pub struct StoreReadings {
    pub device: (StoreEstimate, StoreSnapshot),
    pub host: Option<(StoreEstimate, StoreSnapshot)>,
    pub host_aperture_room: Option<u64>,
}

impl DeviceSample {
    /// Read the opened device and host through one registry. A unified store
    /// is sampled once. Both views must come from the same change epoch.
    pub fn read_memory(
        &self,
        device: &DeviceInner,
        own: &StoreAccount,
        host: &StoreAccount,
        after_idle: bool,
    ) -> StoreReadings {
        assert_eq!(
            own.store_identity(),
            &device.placed_store(Contract::DeviceOnly)
        );
        assert_eq!(
            host.store_identity(),
            &device.placed_store(Contract::Shared)
        );
        let grant = device_grant(device.topology(), device.info(), self);
        let mut readings = self.read_stores(own, host, grant, after_idle);
        if let Some(room) = device.host_tier_headroom() {
            readings.host_aperture_room = Some(room.available);
            let backed = readings
                .host
                .as_ref()
                .unwrap_or(&readings.device)
                .0
                .in_use();
            let limit = aperture_absolute_limit(backed, room.available, room.excess);
            let constraints = crate::execution::constraints_for_contract(
                device.topology(),
                device.info(),
                Contract::Shared,
            )
            .expect("opened device has a Shared placement");
            for id in constraints {
                if matches!(
                    id,
                    ConstraintId::DiscreteHostAperture(_) | ConstraintId::WddmNonLocal(_)
                ) {
                    host.ledger.set_constraint_limit(id, Some(limit));
                }
            }
        }
        readings
    }

    /// Exercise the same projection with a scripted driver observation.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn read_granted(
        &self,
        own: &StoreAccount,
        host: &StoreAccount,
        grant: DeviceGrant,
    ) -> StoreReadings {
        self.read_stores(own, host, grant, false)
    }

    fn read_stores(
        &self,
        own: &StoreAccount,
        host: &StoreAccount,
        grant: DeviceGrant,
        after_idle: bool,
    ) -> StoreReadings {
        assert!(
            std::sync::Arc::ptr_eq(own.changes(), host.changes()),
            "mixed ledger scopes"
        );
        assert_eq!(own.owner(), host.owner());
        let (own, host) = (&own.ledger, &host.ledger);
        let read = |ledger: &Ledger, reading| {
            let estimate = ledger.read_after(self.at(), reading, after_idle);
            (estimate, ledger.snapshot())
        };
        let (device, separate_host) = match (own.same_store(host), grant) {
            (true, DeviceGrant::Host) => (read(host, Reading::host(self.host())), None),
            (true, DeviceGrant::Wired { working_set, left }) => (
                read(
                    host,
                    Reading::unified_with_left(self.host(), working_set, left),
                ),
                None,
            ),
            (true, DeviceGrant::HostLimit { limit, dedicated }) => (
                read(
                    host,
                    Reading::host_limit(self.host(), limit).with_dedicated(dedicated),
                ),
                None,
            ),
            (
                true,
                DeviceGrant::HostBudget {
                    capacity,
                    left,
                    dedicated,
                    dedicated_left,
                },
            ) => (
                read(
                    host,
                    Reading::host_budget(self.host(), capacity, left)
                        .with_dedicated_free(dedicated, dedicated_left),
                ),
                None,
            ),
            (
                false,
                DeviceGrant::Own {
                    capacity,
                    free,
                    cache_reserve,
                    reserve_policy,
                },
            ) => {
                let host_reading = read(host, Reading::host(self.host()));
                let user_limit = match own.store_identity() {
                    StoreIdentity::DeviceMemory(phys) => self
                        .status()
                        .sample
                        .memory_limits
                        .devices
                        .get(phys)
                        .copied()
                        .filter(|l| !l.is_empty())
                        .unwrap_or(self.status().sample.memory_limits.vram),
                    _ => seismic_topology::StoreMemoryLimit::default(),
                };
                let reading = Reading::device_with_limits(
                    capacity,
                    free,
                    own_lag(own.store_identity(), self.host()),
                    user_limit,
                )
                .with_cache_reserve(cache_reserve)
                .with_reserve_policy(reserve_policy);
                (read(own, reading), Some(host_reading))
            }
            (unified, grant) => {
                let stores = if unified { "one store" } else { "two stores" };
                panic!("invariant violated: a device grant {grant:?} read into ledgers of {stores}")
            }
        };
        let host_estimate = &separate_host.as_ref().unwrap_or(&device).0;
        if *host.store_identity() == StoreIdentity::HostRam {
            host.set_constraint_limit(ConstraintId::HostRam, Some(host_estimate.budget()));
        }
        if let Some(cap) = device.0.wired_limit() {
            own.set_constraint_limit(ConstraintId::WiredCeiling, Some(cap));
        }
        if let Some(available) = seismic_discovery::host_commit_headroom() {
            let limit = aperture_absolute_limit(host_estimate.in_use(), available, 0);
            host.set_constraint_limit(ConstraintId::ProcessCommit, Some(limit));
        }
        StoreReadings {
            device,
            host: separate_host,
            host_aperture_room: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum DeviceGrant {
    Host,
    Wired {
        working_set: u64,
        left: Option<u64>,
    },
    HostLimit {
        limit: u64,
        dedicated: u64,
    },
    HostBudget {
        capacity: u64,
        left: u64,
        dedicated: u64,
        dedicated_left: u64,
    },
    Own {
        capacity: u64,
        free: u64,
        cache_reserve: u64,
        reserve_policy: DiscreteCacheReservePolicy,
    },
}

fn device_grant(
    topology: &DeviceTopology,
    executor: &Executor,
    sample: &DeviceSample,
) -> DeviceGrant {
    let path_ids = executor.paths(Contract::DeviceOnly);
    let first = path_ids
        .first()
        .and_then(|path| topology.access_path(*path))
        .expect("an opened device places device storage");
    let grant_from_status = || match sample.status().grant_left(first) {
        Some(Ok(left)) => left.value,
        Some(Err(error)) => panic!(
            "invariant violated: {} read no grant of its own memory: {error}",
            executor.selector()
        ),
        None => {
            panic!("invariant violated: an opened device whose memory is its own reports no grant")
        }
    };
    let unified_totals = |expected: GrantKind| -> (u64, u64) {
        let mut total = 0u64;
        let mut dedicated = 0u64;
        for id in path_ids {
            let path = topology
                .access_path(*id)
                .expect("a placement's path belongs to its topology");
            let grant = path.grant().expect(
                "invariant violated: a unified placement mixes granted and ungranted paths",
            );
            assert_eq!(
                grant.kind, expected,
                "invariant violated: a unified placement mixes grant kinds ({expected:?} vs {:?})",
                grant.kind
            );
            total = total.saturating_add(grant.bytes.value);
            if matches!(
                topology
                    .store(path.store())
                    .expect("a path's store is of its revision")
                    .kind(),
                StoreKind::DeviceMemory(_)
            ) {
                dedicated = dedicated.saturating_add(grant.bytes.value);
            }
        }
        (total, dedicated)
    };
    let store_capacity = |store_id| {
        topology
            .store(store_id)
            .expect("a path's store is of its revision")
            .capacity()
            .value
    };
    match first.grant() {
        None => DeviceGrant::Host,
        Some(grant) => match grant.kind {
            GrantKind::Wired => {
                let (working_set, _) = unified_totals(GrantKind::Wired);
                let left = path_ids
                    .iter()
                    .map(|id| {
                        let path = topology
                            .access_path(*id)
                            .expect("a placement's path belongs to its topology");
                        sample
                            .status()
                            .grant_left(path)
                            .and_then(Result::ok)
                            .map(|reported| reported.value)
                    })
                    .try_fold(0u64, |acc, left| {
                        left.map(|bytes| acc.saturating_add(bytes))
                    });
                DeviceGrant::Wired { working_set, left }
            }
            GrantKind::HostLimit => {
                let (limit, dedicated) = unified_totals(GrantKind::HostLimit);
                DeviceGrant::HostLimit { limit, dedicated }
            }
            GrantKind::HostBudget => {
                let (capacity, dedicated) = unified_totals(GrantKind::HostBudget);
                let grant = sample.grant().unwrap_or_else(|| {
                    panic!(
                        "invariant violated: {} read no grant with its usage",
                        executor.selector()
                    )
                });
                let left = grant.left.min(capacity);
                let dedicated_left = grant.device_local_left.unwrap_or(left).min(dedicated);
                DeviceGrant::HostBudget {
                    capacity,
                    left,
                    dedicated,
                    dedicated_left,
                }
            }
            GrantKind::DeviceUnopened => {
                let store_id = first.store();
                let capacity = store_capacity(store_id);
                let free = sample
                    .grant()
                    .map_or_else(grant_from_status, |grant| grant.left)
                    .min(capacity);
                let used = capacity.saturating_sub(free);
                let user_limit = sample.status().sample.memory_limits.for_store(topology, store_id);
                let (mut cache_reserve, reserve_policy) =
                    discrete_own_cache_reserve(executor, capacity, used);
                if reserve_policy == DiscreteCacheReservePolicy::Fixed {
                    cache_reserve =
                        cache_reserve.saturating_sub(user_limit.reserve_bytes.unwrap_or(0));
                }
                DeviceGrant::Own {
                    capacity,
                    free,
                    cache_reserve,
                    reserve_policy,
                }
            }
            GrantKind::DeviceOpened => {
                let store_id = first.store();
                let capacity = store_capacity(store_id);
                let free = grant_from_status().min(capacity);
                let used = capacity.saturating_sub(free);
                let user_limit = sample.status().sample.memory_limits.for_store(topology, store_id);
                let (mut cache_reserve, reserve_policy) =
                    discrete_own_cache_reserve(executor, capacity, used);
                if reserve_policy == DiscreteCacheReservePolicy::Fixed {
                    cache_reserve =
                        cache_reserve.saturating_sub(user_limit.reserve_bytes.unwrap_or(0));
                }
                DeviceGrant::Own {
                    capacity,
                    free,
                    cache_reserve,
                    reserve_policy,
                }
            }
            GrantKind::DiscreteHostAperture => {
                panic!(
                    "invariant violated: {} DeviceOnly placement carries DiscreteHostAperture",
                    executor.selector()
                )
            }
        },
    }
}

fn discrete_own_cache_reserve(
    executor: &Executor,
    capacity: u64,
    used: u64,
) -> (u64, DiscreteCacheReservePolicy) {
    let policy = DiscreteCacheReservePolicy::for_discrete_executor(executor);
    let reserve = match policy {
        DiscreteCacheReservePolicy::TtmSpill => discrete_device_cache_reserve(capacity, used),
        DiscreteCacheReservePolicy::WddmLocal => wddm_local_cache_reserve(capacity),
        DiscreteCacheReservePolicy::Fixed => match executor.backend() {
            BackendName::Cuda => discrete_cuda_elastic_headroom(capacity),
            _ => 0,
        },
    };
    (reserve, policy)
}

/// Convert a live discrete host-tier aperture headroom report (`available`
/// additional bytes above current usage, or `excess` bytes over ceiling) into
/// an absolute shared [`ConstraintId`] ceiling at the same reading
/// epoch using lag-reconciled `visible_own_backed` bytes (`in_use()`,
/// excluding unbacked promises).
pub fn aperture_absolute_limit(visible_own_backed: u64, available: u64, excess: u64) -> u64 {
    visible_own_backed
        .saturating_add(available)
        .saturating_sub(excess)
}

pub fn own_lag(store: &StoreIdentity, host: &HostSample) -> Lag {
    match store {
        StoreIdentity::HostRam => host.lag,
        StoreIdentity::DeviceMemory(_) => Lag {
            release: Duration::ZERO,
            growth: Duration::ZERO,
        },
        StoreIdentity::Volume(_) => {
            panic!("invariant violated: a volume's changes are read into no ledger")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Grant;
    use seismic_memory::ledger::Ledgers;
    use seismic_memory::observation::{ColdPages, Counted, Supply};
    use seismic_topology::fixtures::{
        GB, STRIX_HALO_WINDOWS_DEDICATED, STRIX_HALO_WINDOWS_HEAPS, STRIX_HALO_WINDOWS_HOST,
        recorded,
    };
    use std::time::Instant;

    fn windows_status(total: u64, free: u64, at: Instant) -> seismic_discovery::Status {
        let host = HostSample {
            at,
            page_bytes: 4096,
            total,
            supply: Supply {
                free_beyond_target: i64::try_from(free).unwrap(),
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: Counted {
                at,
                lag: Duration::ZERO,
            },
            cold: ColdPages::default(),
            evicted_anon: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: None,
            lag: Lag {
                release: Duration::ZERO,
                growth: Duration::ZERO,
            },
            user_reserve: 0,
            user_cap: None,
        };
        seismic_discovery::Status {
            sample: seismic_discovery::Sample {
                taken: std::time::SystemTime::now(),
                host,
                volumes: Vec::new(),
                executors: Vec::new(),
                grants: Vec::new(),
                memory_limits: seismic_topology::MemoryLimits::default(),
            },
            runtime: seismic_discovery::RuntimeStatus::default(),
        }
    }

    #[test]
    fn host_budget_device_grant_bounds_dedicated_left_by_device_local_headroom() {
        let topology = recorded::strix_halo_windows();
        let vulkan = topology
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Vulkan)
            .expect("Strix Halo Windows fixture has Vulkan executor");
        let expected_capacity: u64 = STRIX_HALO_WINDOWS_HEAPS.iter().sum();

        let scope = Ledgers::new();
        let now = Instant::now();
        let status = windows_status(STRIX_HALO_WINDOWS_HOST, 20 * GB, now);

        // 1. Legacy grant with `device_local_left: None` falls back to `left.min(dedicated)`.
        let sample_aggregate = DeviceSample::settled_with(
            scope.changes(),
            || Some(Grant::of(100 * GB)),
            || now,
            || status.clone(),
        );
        match device_grant(&topology, vulkan, &sample_aggregate) {
            DeviceGrant::HostBudget {
                capacity,
                left,
                dedicated,
                dedicated_left,
            } => {
                assert_eq!(capacity, expected_capacity);
                assert_eq!(left, 100 * GB);
                assert_eq!(dedicated, STRIX_HALO_WINDOWS_DEDICATED);
                assert_eq!(dedicated_left, STRIX_HALO_WINDOWS_DEDICATED);
            }
            other => panic!("expected HostBudget, got {other:?}"),
        }

        // 2. Exhausted dedicated VGM (`device_local_left == Some(0)`) with 10 GB still
        //    free on shared `heap0` MUST report `dedicated_left == 0` so `heap0` is never
        //    double-counted as free dedicated VRAM.
        let sample_spilled = DeviceSample::settled_with(
            scope.changes(),
            || {
                Some(Grant {
                    left: 10 * GB,
                    device_local_left: Some(0),
                    max_block_left: Some(10 * GB),
                })
            },
            || now,
            || status.clone(),
        );
        match device_grant(&topology, vulkan, &sample_spilled) {
            DeviceGrant::HostBudget {
                capacity,
                left,
                dedicated,
                dedicated_left,
            } => {
                assert_eq!(capacity, expected_capacity);
                assert_eq!(left, 10 * GB);
                assert_eq!(dedicated, STRIX_HALO_WINDOWS_DEDICATED);
                assert_eq!(dedicated_left, 0);
            }
            other => panic!("expected HostBudget, got {other:?}"),
        }

        // 3. Partial dedicated VGM remaining (`device_local_left == Some(4 GB)`) clamps cleanly.
        let sample_partial = DeviceSample::settled_with(
            scope.changes(),
            || {
                Some(Grant {
                    left: 10 * GB,
                    device_local_left: Some(4 * GB),
                    max_block_left: Some(6 * GB),
                })
            },
            || now,
            || status.clone(),
        );
        match device_grant(&topology, vulkan, &sample_partial) {
            DeviceGrant::HostBudget {
                left,
                dedicated_left,
                ..
            } => {
                assert_eq!(left, 10 * GB);
                assert_eq!(dedicated_left, 4 * GB);
            }
            other => panic!("expected HostBudget, got {other:?}"),
        }
    }
}
