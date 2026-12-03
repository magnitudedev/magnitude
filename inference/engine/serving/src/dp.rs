//! Multi-replica Data Parallel (DP) request dispatcher for 100%-overlap models.
//!
//! When `PlacementPlan::full_model_overlap_funded` is `true`
//! and `P >= 2` replicas hold full copies of the model weights, serving can
//! decouple single-request latency from multi-request throughput:
//!
//! - **Single-request load (`active_requests == 1`)**: returns
//!   [`DispatchMode::SingleRequest`] so execution follows the cost model's
//!   per-`M` dispatch (multi-GPU prefill, rank-0 decode when comm > Δbw).
//! - **Multi-request concurrent load (`active_requests >= 2`)**: routes each
//!   independent request to a single replica with [`DispatchMode::DataParallel`]
//!   (zero cross-GPU synchronization), balancing projected weighted load
//!   `(active_tokens + effective_work) / throughput_rate` with committed
//!   prefix-cache affinity (`cache_salt` + prefix hash) and strict cumulative
//!   KV-headroom enforcement.
//! - **`P = 1` (or `!full_model_overlap_funded`)**: degenerates to a lock-free
//!   inline rank-0 path (`ReplicaDispatcher::single` has zero locks, zero
//!   atomics, and zero allocations; bounded single-replica topologies enforce
//!   cumulative KV headroom via a lock-free atomic CAS).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use thiserror::Error;

/// Upper bound on tracked prefix-affinity entries to keep memory bounded.
const MAX_TRACKED_PREFIXES: usize = 4096;

/// Hardware and KV capacity description for one model replica (one rank in `0..P`).
#[derive(Clone, Debug, PartialEq)]
pub struct ReplicaSpec {
    /// Physical device index (matching `PlacementPlan::active_devices[rank]`).
    pub device_index: usize,
    /// Relative or measured throughput rate (e.g. decode tok/s or bandwidth weight).
    /// Must be finite and strictly positive.
    pub throughput_rate: f64,
    /// Available KV cache capacity in tokens on this replica.
    pub kv_capacity_tokens: u64,
}

/// Topology configuration for [`ReplicaDispatcher`].
#[derive(Clone, Debug, PartialEq)]
pub struct ReplicaTopology {
    /// Per-rank replica descriptors ordered by descending speed (rank 0 is primary).
    pub replicas: Vec<ReplicaSpec>,
    /// Mirrors `PlacementPlan::full_model_overlap_funded`. Multi-replica DP is
    /// only active when `replicas.len() >= 2 && full_model_overlap_funded`.
    pub full_model_overlap_funded: bool,
}

/// Identifies a prefix-cache partition and shared prompt prefix for replica affinity.
///
/// Requests with different `cache_salt` values never share prefix affinity,
/// matching the `cache_salt` isolation semantics of the serving protocols.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PrefixAffinityKey {
    /// Optional `cache_salt` partition.
    pub cache_salt: Option<String>,
    /// Hash of the shared prompt prefix (e.g. system prompt or conversation prefix).
    pub prefix_hash: u64,
}

impl PrefixAffinityKey {
    pub fn new(cache_salt: Option<String>, prefix_hash: u64) -> Self {
        Self {
            cache_salt,
            prefix_hash,
        }
    }
}

/// Prefix-cache affinity hint attached to a [`DispatchRequest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixAffinity {
    /// Cache partition and prefix identity.
    pub key: PrefixAffinityKey,
    /// Estimated number of prompt tokens covered by the shared prefix.
    /// Discounted from recomputation work only on replicas where `key` has been
    /// explicitly committed via [`ReplicaDispatcher::commit_prefix_cached`].
    pub prefix_tokens: u64,
}

/// Admission inputs for routing one request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchRequest {
    /// Estimated compute work in tokens (e.g. prompt + expected decode tokens)
    /// used for weighted load balancing across heterogeneous replicas.
    pub work_tokens: u64,
    /// Peak KV cache tokens required by the request (prompt + max output tokens).
    pub kv_tokens: u64,
    /// Optional prefix-cache affinity hint.
    pub prefix_affinity: Option<PrefixAffinity>,
}

impl DispatchRequest {
    pub fn new(work_tokens: u64, kv_tokens: u64) -> Self {
        Self {
            work_tokens,
            kv_tokens,
            prefix_affinity: None,
        }
    }

    pub fn with_prefix_affinity(mut self, affinity: PrefixAffinity) -> Self {
        self.prefix_affinity = Some(affinity);
        self
    }
}

/// Execution dispatch mode selected for an admitted request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchMode {
    /// Single-request (or `P = 1` / non-replicated) execution: follow
    /// `PlacementPlan`'s per-`M` dispatch (multi-GPU prefill, rank-0 decode
    /// when comm > Δbw; or direct rank-0 on `P = 1`).
    SingleRequest,
    /// Multi-request Data Parallel execution (`P >= 2`, 100%-overlap funded,
    /// `active_requests >= 2`): independent request routed to `replica` with
    /// zero cross-GPU synchronization.
    DataParallel { replica: usize },
}

/// Errors returned by [`ReplicaDispatcher`] construction, admission, and load updates.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum DispatchError {
    #[error("replica topology must contain at least one replica")]
    EmptyTopology,
    #[error("replica {rank} has invalid throughput rate {rate} (must be finite and > 0)")]
    InvalidThroughputRate { rank: usize, rate: f64 },
    #[error(
        "insufficient KV headroom across all replicas: required {required_tokens} tokens, max available {max_available_tokens}"
    )]
    InsufficientKvHeadroom {
        required_tokens: u64,
        max_available_tokens: u64,
    },
}

/// Point-in-time load and headroom snapshot for one replica.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplicaStats {
    pub rank: usize,
    pub device_index: usize,
    pub throughput_rate: f64,
    pub active_requests: usize,
    pub active_tokens: u64,
    pub weighted_load: f64,
    pub kv_used_tokens: u64,
    pub kv_capacity_tokens: u64,
    pub kv_headroom_tokens: u64,
}

#[derive(Clone, Debug)]
struct ReplicaSlot {
    device_index: usize,
    throughput_rate: f64,
    kv_capacity_tokens: u64,
    active_requests: usize,
    active_tokens: u64,
    kv_used_tokens: u64,
}

impl ReplicaSlot {
    fn kv_headroom(&self) -> u64 {
        self.kv_capacity_tokens.saturating_sub(self.kv_used_tokens)
    }

    fn can_fit_kv(&self, kv_tokens: u64) -> bool {
        self.kv_used_tokens
            .checked_add(kv_tokens)
            .is_some_and(|used| used <= self.kv_capacity_tokens)
    }

    fn stats(&self, rank: usize) -> ReplicaStats {
        ReplicaStats {
            rank,
            device_index: self.device_index,
            throughput_rate: self.throughput_rate,
            active_requests: self.active_requests,
            active_tokens: self.active_tokens,
            weighted_load: self.active_tokens as f64 / self.throughput_rate,
            kv_used_tokens: self.kv_used_tokens,
            kv_capacity_tokens: self.kv_capacity_tokens,
            kv_headroom_tokens: self.kv_headroom(),
        }
    }
}

#[derive(Debug)]
struct MultiReplicaState {
    replicas: Vec<ReplicaSlot>,
    total_active_requests: usize,
    /// Maps a committed prefix affinity key to `(rank, cached_tokens)` entries.
    /// Populated only by explicit `commit_prefix_cached` after prefill commits,
    /// and cleared by `evict_prefix_cached`.
    prefix_owners: HashMap<PrefixAffinityKey, Vec<(usize, u64)>>,
    /// Insertion order for bounded eviction of `prefix_owners`.
    prefix_order: VecDeque<PrefixAffinityKey>,
}

impl MultiReplicaState {
    fn new(specs: Vec<ReplicaSpec>) -> Self {
        let replicas = specs
            .into_iter()
            .map(|spec| ReplicaSlot {
                device_index: spec.device_index,
                throughput_rate: spec.throughput_rate,
                kv_capacity_tokens: spec.kv_capacity_tokens,
                active_requests: 0,
                active_tokens: 0,
                kv_used_tokens: 0,
            })
            .collect();
        Self {
            replicas,
            total_active_requests: 0,
            prefix_owners: HashMap::new(),
            prefix_order: VecDeque::new(),
        }
    }

    fn commit_prefix(&mut self, rank: usize, key: PrefixAffinityKey, cached_tokens: u64) {
        assert!(
            rank < self.replicas.len(),
            "replica rank {rank} out of bounds for {} replicas",
            self.replicas.len()
        );
        if cached_tokens == 0 {
            self.evict_prefix(rank, &key);
            return;
        }
        if let Some(entries) = self.prefix_owners.get_mut(&key) {
            if let Some((_, tokens)) = entries.iter_mut().find(|(r, _)| *r == rank) {
                *tokens = cached_tokens;
            } else {
                entries.push((rank, cached_tokens));
            }
            return;
        }
        if self.prefix_owners.len() >= MAX_TRACKED_PREFIXES
            && let Some(evicted) = self.prefix_order.pop_front()
        {
            self.prefix_owners.remove(&evicted);
        }
        self.prefix_order.push_back(key.clone());
        self.prefix_owners.insert(key, vec![(rank, cached_tokens)]);
    }

    fn evict_prefix(&mut self, rank: usize, key: &PrefixAffinityKey) {
        assert!(
            rank < self.replicas.len(),
            "replica rank {rank} out of bounds for {} replicas",
            self.replicas.len()
        );
        let remove_key = if let Some(entries) = self.prefix_owners.get_mut(key) {
            entries.retain(|(r, _)| *r != rank);
            entries.is_empty()
        } else {
            false
        };
        if remove_key {
            self.prefix_owners.remove(key);
            self.prefix_order.retain(|k| k != key);
        }
    }

    fn committed_prefix_tokens(&self, key: &PrefixAffinityKey, rank: usize) -> Option<u64> {
        self.prefix_owners
            .get(key)
            .and_then(|entries| entries.iter().find(|(r, _)| *r == rank).map(|(_, t)| *t))
    }

    fn select_replica(
        &self,
        request: &DispatchRequest,
        is_single_request: bool,
    ) -> Result<(usize, u64), DispatchError> {
        let raw_work = request.work_tokens.max(1);

        // Single-request path prefers rank 0 (the primary/fastest rank in
        // `PlacementPlan`) whenever rank 0 has sufficient KV headroom.
        if is_single_request && self.replicas[0].can_fit_kv(request.kv_tokens) {
            let discount = request
                .prefix_affinity
                .as_ref()
                .and_then(|affinity| {
                    self.committed_prefix_tokens(&affinity.key, 0)
                        .map(|committed| affinity.prefix_tokens.min(committed))
                })
                .unwrap_or(0);
            let effective_work = raw_work.saturating_sub(discount).max(1);
            return Ok((0, effective_work));
        }

        let mut best: Option<(usize, f64, bool, usize, u64, u64)> = None;

        for (rank, replica) in self.replicas.iter().enumerate() {
            if !replica.can_fit_kv(request.kv_tokens) {
                continue;
            }
            let committed = request
                .prefix_affinity
                .as_ref()
                .and_then(|affinity| self.committed_prefix_tokens(&affinity.key, rank));
            let has_affinity = committed.is_some();
            let discount = match (&request.prefix_affinity, committed) {
                (Some(affinity), Some(committed_tokens)) => {
                    affinity.prefix_tokens.min(committed_tokens)
                }
                _ => 0,
            };
            let effective_work = raw_work.saturating_sub(discount).max(1);
            let projected_load =
                replica.active_tokens.saturating_add(effective_work) as f64 / replica.throughput_rate;
            let headroom = replica.kv_headroom();

            let is_better = match best {
                None => true,
                Some((
                    best_rank,
                    best_load,
                    best_affinity,
                    best_active,
                    best_headroom,
                    _best_work,
                )) => projected_load
                    .total_cmp(&best_load)
                    .then_with(|| (!has_affinity).cmp(&(!best_affinity)))
                    .then_with(|| replica.active_requests.cmp(&best_active))
                    .then_with(|| best_headroom.cmp(&headroom))
                    .then_with(|| rank.cmp(&best_rank))
                    .is_lt(),
            };

            if is_better {
                best = Some((
                    rank,
                    projected_load,
                    has_affinity,
                    replica.active_requests,
                    headroom,
                    effective_work,
                ));
            }
        }

        match best {
            Some((rank, _, _, _, _, effective_work)) => Ok((rank, effective_work)),
            None => {
                let max_available_tokens = self
                    .replicas
                    .iter()
                    .map(ReplicaSlot::kv_headroom)
                    .max()
                    .unwrap_or(0);
                Err(DispatchError::InsufficientKvHeadroom {
                    required_tokens: request.kv_tokens,
                    max_available_tokens,
                })
            }
        }
    }
}

#[derive(Clone, Debug)]
enum DispatcherInner {
    /// `P = 1` or `!full_model_overlap_funded`: lock-free inline rank-0 dispatch.
    /// When `kv_used` is `None` (`ReplicaDispatcher::single`), there are zero
    /// locks, zero atomics, and zero allocations. When `kv_capacity_tokens` is
    /// finite (`< u64::MAX`), `kv_used` enforces cumulative KV headroom across
    /// concurrent leases via a lock-free atomic CAS.
    Single {
        device_index: usize,
        throughput_rate: f64,
        kv_capacity_tokens: u64,
        replica_count: usize,
        kv_used: Option<Arc<AtomicU64>>,
    },
    /// `P >= 2` with `full_model_overlap_funded == true`.
    Multi(Arc<Mutex<MultiReplicaState>>),
}

/// Multi-replica Data Parallel request dispatcher.
///
/// Cheap to clone (`Copy`-equivalent for unbounded `P = 1`, `Arc` clone for
/// bounded `Single` or `P >= 2`) and safe to share across protocol handlers.
#[derive(Clone, Debug)]
pub struct ReplicaDispatcher {
    inner: DispatcherInner,
}

impl ReplicaDispatcher {
    /// Zero-overhead `P = 1` dispatcher targeting `device_index` directly with
    /// unbounded KV pass-through (zero locks, zero atomics, zero allocations).
    pub fn single(device_index: usize) -> Self {
        Self {
            inner: DispatcherInner::Single {
                device_index,
                throughput_rate: 1.0,
                kv_capacity_tokens: u64::MAX,
                replica_count: 1,
                kv_used: None,
            },
        }
    }

    /// Construct a dispatcher from a [`ReplicaTopology`].
    ///
    /// When `replicas.len() == 1` or `!full_model_overlap_funded`, degenerates
    /// automatically to the lock-free single-replica path while still enforcing
    /// cumulative KV headroom whenever `kv_capacity_tokens < u64::MAX`.
    pub fn new(topology: ReplicaTopology) -> Result<Self, DispatchError> {
        if topology.replicas.is_empty() {
            return Err(DispatchError::EmptyTopology);
        }
        for (rank, replica) in topology.replicas.iter().enumerate() {
            if !replica.throughput_rate.is_finite() || replica.throughput_rate <= 0.0 {
                return Err(DispatchError::InvalidThroughputRate {
                    rank,
                    rate: replica.throughput_rate,
                });
            }
        }

        if topology.replicas.len() == 1 || !topology.full_model_overlap_funded {
            let primary = &topology.replicas[0];
            let kv_used = if primary.kv_capacity_tokens < u64::MAX {
                Some(Arc::new(AtomicU64::new(0)))
            } else {
                None
            };
            return Ok(Self {
                inner: DispatcherInner::Single {
                    device_index: primary.device_index,
                    throughput_rate: primary.throughput_rate,
                    kv_capacity_tokens: primary.kv_capacity_tokens,
                    replica_count: topology.replicas.len(),
                    kv_used,
                },
            });
        }

        Ok(Self {
            inner: DispatcherInner::Multi(Arc::new(Mutex::new(MultiReplicaState::new(
                topology.replicas,
            )))),
        })
    }

    /// Number of replicas in the underlying topology (`P`).
    pub fn replica_count(&self) -> usize {
        match &self.inner {
            DispatcherInner::Single { replica_count, .. } => *replica_count,
            DispatcherInner::Multi(state) => state
                .lock()
                .expect("replica dispatcher lock poisoned")
                .replicas
                .len(),
        }
    }

    /// Whether multi-replica Data Parallel routing is enabled (`P >= 2` and
    /// `full_model_overlap_funded`).
    pub fn is_dp_enabled(&self) -> bool {
        matches!(self.inner, DispatcherInner::Multi(_))
    }

    /// Current number of in-flight leased requests tracked by the multi-replica
    /// dispatcher (`0` on the lock-free `P = 1` fast path).
    pub fn active_requests(&self) -> usize {
        match &self.inner {
            DispatcherInner::Single { .. } => 0,
            DispatcherInner::Multi(state) => state
                .lock()
                .expect("replica dispatcher lock poisoned")
                .total_active_requests,
        }
    }

    /// Whether the dispatcher is currently operating in multi-request Data
    /// Parallel mode (`is_dp_enabled() && active_requests() >= 2`).
    pub fn is_dp_active(&self) -> bool {
        self.is_dp_enabled() && self.active_requests() >= 2
    }

    /// Record that `rank` has committed `cached_tokens` of `key` into its KV
    /// prefix cache (call only after prefill actually commits the prefix).
    ///
    /// Passing `cached_tokens == 0` evicts `key` from `rank`. No-op on the
    /// single-replica fast path.
    pub fn commit_prefix_cached(
        &self,
        rank: usize,
        key: PrefixAffinityKey,
        cached_tokens: u64,
    ) {
        if let DispatcherInner::Multi(state) = &self.inner {
            state
                .lock()
                .expect("replica dispatcher lock poisoned")
                .commit_prefix(rank, key, cached_tokens);
        }
    }

    /// Record that `key` has been evicted from `rank`'s KV prefix cache.
    /// No-op on the single-replica fast path.
    pub fn evict_prefix_cached(&self, rank: usize, key: &PrefixAffinityKey) {
        if let DispatcherInner::Multi(state) = &self.inner {
            state
                .lock()
                .expect("replica dispatcher lock poisoned")
                .evict_prefix(rank, key);
        }
    }

    /// Admit a request and return an RAII [`ReplicaLease`] that releases the
    /// replica's load and KV reservation on drop.
    ///
    /// Admission does **not** mark `request.prefix_affinity` as cached; callers
    /// must invoke [`Self::commit_prefix_cached`] (or
    /// [`ReplicaLease::commit_prefix_cached`]) once prefill commits.
    pub fn admit(&self, request: &DispatchRequest) -> Result<ReplicaLease, DispatchError> {
        match &self.inner {
            DispatcherInner::Single {
                device_index,
                kv_capacity_tokens,
                kv_used,
                ..
            } => {
                let release = if let Some(used_counter) = kv_used {
                    let cap = *kv_capacity_tokens;
                    used_counter
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                            used.checked_add(request.kv_tokens)
                                .filter(|&next| next <= cap)
                        })
                        .map_err(|observed| DispatchError::InsufficientKvHeadroom {
                            required_tokens: request.kv_tokens,
                            max_available_tokens: cap.saturating_sub(observed),
                        })?;
                    LeaseRelease::SingleKv {
                        kv_used: Arc::clone(used_counter),
                        kv_capacity_tokens: cap,
                    }
                } else {
                    LeaseRelease::None
                };
                Ok(ReplicaLease {
                    rank: 0,
                    device_index: *device_index,
                    mode: DispatchMode::SingleRequest,
                    charged_work_tokens: 0,
                    charged_kv_tokens: request.kv_tokens,
                    release,
                })
            }
            DispatcherInner::Multi(state) => {
                let mut guard = state.lock().expect("replica dispatcher lock poisoned");
                let is_single_request = guard.total_active_requests == 0;
                let (rank, effective_work) = guard.select_replica(request, is_single_request)?;

                let slot = &mut guard.replicas[rank];
                slot.active_requests += 1;
                slot.active_tokens = slot.active_tokens.saturating_add(effective_work);
                slot.kv_used_tokens = slot.kv_used_tokens.saturating_add(request.kv_tokens);
                let device_index = slot.device_index;
                guard.total_active_requests += 1;

                let mode = if is_single_request {
                    DispatchMode::SingleRequest
                } else {
                    DispatchMode::DataParallel { replica: rank }
                };

                Ok(ReplicaLease {
                    rank,
                    device_index,
                    mode,
                    charged_work_tokens: effective_work,
                    charged_kv_tokens: request.kv_tokens,
                    release: LeaseRelease::Multi(Arc::clone(state)),
                })
            }
        }
    }

    /// Snapshot per-replica load and KV headroom statistics.
    pub fn replica_stats(&self) -> Vec<ReplicaStats> {
        match &self.inner {
            DispatcherInner::Single {
                device_index,
                throughput_rate,
                kv_capacity_tokens,
                kv_used,
                ..
            } => {
                let used = kv_used
                    .as_ref()
                    .map_or(0, |counter| counter.load(Ordering::Acquire));
                vec![ReplicaStats {
                    rank: 0,
                    device_index: *device_index,
                    throughput_rate: *throughput_rate,
                    active_requests: 0,
                    active_tokens: 0,
                    weighted_load: 0.0,
                    kv_used_tokens: used,
                    kv_capacity_tokens: *kv_capacity_tokens,
                    kv_headroom_tokens: kv_capacity_tokens.saturating_sub(used),
                }]
            }
            DispatcherInner::Multi(state) => {
                let guard = state.lock().expect("replica dispatcher lock poisoned");
                guard
                    .replicas
                    .iter()
                    .enumerate()
                    .map(|(rank, slot)| slot.stats(rank))
                    .collect()
            }
        }
    }
}

#[derive(Debug)]
enum LeaseRelease {
    /// Unbounded `P = 1` pass-through: zero locks, zero atomics, zero allocations.
    None,
    /// Bounded `Single` topology: lock-free atomic KV accounting.
    SingleKv {
        kv_used: Arc<AtomicU64>,
        kv_capacity_tokens: u64,
    },
    /// Multi-replica DP topology.
    Multi(Arc<Mutex<MultiReplicaState>>),
}

/// RAII lease returned by [`ReplicaDispatcher::admit`].
///
/// Dropping the lease automatically releases the request's active count,
/// weighted token load, and KV headroom reservation. On unbounded `P = 1`
/// (`ReplicaDispatcher::single`), dropping is a lock-free, atomic-free no-op.
#[derive(Debug)]
pub struct ReplicaLease {
    rank: usize,
    device_index: usize,
    mode: DispatchMode,
    charged_work_tokens: u64,
    charged_kv_tokens: u64,
    release: LeaseRelease,
}

impl ReplicaLease {
    /// Selected dispatch mode for this request.
    pub fn mode(&self) -> DispatchMode {
        self.mode
    }

    /// Assigned replica rank (`0..P`).
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Physical device index of the assigned replica.
    pub fn device_index(&self) -> usize {
        self.device_index
    }

    /// Commit `cached_tokens` of `key` as resident on this lease's replica
    /// (call once prefill completes and the prefix is retained in KV).
    pub fn commit_prefix_cached(&self, key: PrefixAffinityKey, cached_tokens: u64) {
        if let LeaseRelease::Multi(state) = &self.release {
            state
                .lock()
                .expect("replica dispatcher lock poisoned")
                .commit_prefix(self.rank, key, cached_tokens);
        }
    }

    /// Adjust the leased request's remaining work and KV usage in place
    /// (for example, once prefill finishes or as decode grows KV).
    ///
    /// Enforces cumulative `kv_used_tokens <= kv_capacity_tokens` in both
    /// bounded `Single` and `Multi` modes, returning
    /// [`DispatchError::InsufficientKvHeadroom`] on overflow.
    pub fn update_load(&mut self, work_tokens: u64, kv_tokens: u64) -> Result<(), DispatchError> {
        match &self.release {
            LeaseRelease::None => {
                self.charged_kv_tokens = kv_tokens;
                Ok(())
            }
            LeaseRelease::SingleKv {
                kv_used,
                kv_capacity_tokens,
            } => {
                let cap = *kv_capacity_tokens;
                let prev_kv = self.charged_kv_tokens;
                kv_used
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                        let base = used.saturating_sub(prev_kv);
                        base.checked_add(kv_tokens).filter(|&next| next <= cap)
                    })
                    .map_err(|observed| {
                        let base = observed.saturating_sub(prev_kv);
                        DispatchError::InsufficientKvHeadroom {
                            required_tokens: kv_tokens,
                            max_available_tokens: cap.saturating_sub(base),
                        }
                    })?;
                self.charged_kv_tokens = kv_tokens;
                Ok(())
            }
            LeaseRelease::Multi(state) => {
                let mut guard = state.lock().expect("replica dispatcher lock poisoned");
                let slot = &mut guard.replicas[self.rank];

                let base_kv = slot.kv_used_tokens.saturating_sub(self.charged_kv_tokens);
                let new_kv_used = base_kv.checked_add(kv_tokens).ok_or_else(|| {
                    DispatchError::InsufficientKvHeadroom {
                        required_tokens: kv_tokens,
                        max_available_tokens: slot.kv_capacity_tokens.saturating_sub(base_kv),
                    }
                })?;
                if new_kv_used > slot.kv_capacity_tokens {
                    return Err(DispatchError::InsufficientKvHeadroom {
                        required_tokens: kv_tokens,
                        max_available_tokens: slot.kv_capacity_tokens.saturating_sub(base_kv),
                    });
                }

                let new_work = work_tokens.max(1);
                slot.active_tokens = slot
                    .active_tokens
                    .saturating_sub(self.charged_work_tokens)
                    .saturating_add(new_work);
                slot.kv_used_tokens = new_kv_used;
                self.charged_work_tokens = new_work;
                self.charged_kv_tokens = kv_tokens;
                Ok(())
            }
        }
    }
}

impl Drop for ReplicaLease {
    fn drop(&mut self) {
        match std::mem::replace(&mut self.release, LeaseRelease::None) {
            LeaseRelease::None => {}
            LeaseRelease::SingleKv { kv_used, .. } => {
                kv_used.fetch_sub(self.charged_kv_tokens, Ordering::AcqRel);
            }
            LeaseRelease::Multi(state) => {
                if let Ok(mut guard) = state.lock() {
                    let slot = &mut guard.replicas[self.rank];
                    slot.active_requests = slot.active_requests.saturating_sub(1);
                    slot.active_tokens =
                        slot.active_tokens.saturating_sub(self.charged_work_tokens);
                    slot.kv_used_tokens =
                        slot.kv_used_tokens.saturating_sub(self.charged_kv_tokens);
                    guard.total_active_requests = guard.total_active_requests.saturating_sub(1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symmetric_2_gpu(kv_capacity_tokens: u64) -> ReplicaDispatcher {
        ReplicaDispatcher::new(ReplicaTopology {
            replicas: vec![
                ReplicaSpec {
                    device_index: 0,
                    throughput_rate: 100.0,
                    kv_capacity_tokens,
                },
                ReplicaSpec {
                    device_index: 1,
                    throughput_rate: 100.0,
                    kv_capacity_tokens,
                },
            ],
            full_model_overlap_funded: true,
        })
        .expect("valid symmetric topology")
    }

    fn asymmetric_5090_3090(kv_capacity_tokens: u64) -> ReplicaDispatcher {
        // Rank 0: RTX 5090 (~66% combined throughput), Rank 1: RTX 3090 (~34%).
        ReplicaDispatcher::new(ReplicaTopology {
            replicas: vec![
                ReplicaSpec {
                    device_index: 0,
                    throughput_rate: 66.0,
                    kv_capacity_tokens,
                },
                ReplicaSpec {
                    device_index: 1,
                    throughput_rate: 34.0,
                    kv_capacity_tokens,
                },
            ],
            full_model_overlap_funded: true,
        })
        .expect("valid asymmetric topology")
    }

    #[test]
    fn p1_zero_overhead_direct_rank0_parity() {
        let direct = ReplicaDispatcher::single(0);
        assert_eq!(direct.replica_count(), 1);
        assert!(!direct.is_dp_enabled());
        assert!(!direct.is_dp_active());

        let req = DispatchRequest::new(1024, 2048);
        let l1 = direct.admit(&req).expect("admit 1");
        let l2 = direct.admit(&req).expect("admit 2");
        assert_eq!(l1.mode(), DispatchMode::SingleRequest);
        assert_eq!(l2.mode(), DispatchMode::SingleRequest);
        assert_eq!(l1.rank(), 0);
        assert_eq!(l2.rank(), 0);
        assert_eq!(l1.device_index(), 0);
        assert!(
            matches!(l1.release, LeaseRelease::None),
            "P=1 single() lease must hold no lock/atomic/Arc state"
        );
        assert!(
            matches!(l2.release, LeaseRelease::None),
            "P=1 single() lease must hold no lock/atomic/Arc state"
        );
        assert!(!direct.is_dp_active());

        // Non-funded P=2 also degenerates to the lock-free single path.
        let non_funded = ReplicaDispatcher::new(ReplicaTopology {
            replicas: vec![
                ReplicaSpec {
                    device_index: 0,
                    throughput_rate: 66.0,
                    kv_capacity_tokens: 4096,
                },
                ReplicaSpec {
                    device_index: 1,
                    throughput_rate: 34.0,
                    kv_capacity_tokens: 4096,
                },
            ],
            full_model_overlap_funded: false,
        })
        .expect("valid non-funded topology");
        assert_eq!(non_funded.replica_count(), 2);
        assert!(!non_funded.is_dp_enabled());
        let l3 = non_funded.admit(&req).expect("admit non-funded");
        assert_eq!(l3.mode(), DispatchMode::SingleRequest);
        assert!(matches!(l3.release, LeaseRelease::SingleKv { .. }));
    }

    #[test]
    fn topology_validation_rejects_empty_and_non_positive_rates() {
        assert_eq!(
            ReplicaDispatcher::new(ReplicaTopology {
                replicas: vec![],
                full_model_overlap_funded: true,
            })
            .unwrap_err(),
            DispatchError::EmptyTopology
        );
        assert!(matches!(
            ReplicaDispatcher::new(ReplicaTopology {
                replicas: vec![ReplicaSpec {
                    device_index: 0,
                    throughput_rate: 0.0,
                    kv_capacity_tokens: 1024,
                }],
                full_model_overlap_funded: true,
            }),
            Err(DispatchError::InvalidThroughputRate { rank: 0, .. })
        ));
        assert!(matches!(
            ReplicaDispatcher::new(ReplicaTopology {
                replicas: vec![ReplicaSpec {
                    device_index: 0,
                    throughput_rate: f64::NAN,
                    kv_capacity_tokens: 1024,
                }],
                full_model_overlap_funded: true,
            }),
            Err(DispatchError::InvalidThroughputRate { rank: 0, .. })
        ));
    }

    #[test]
    fn symmetric_2_replica_dp_load_balancing() {
        let dp = symmetric_2_gpu(100_000);
        assert!(dp.is_dp_enabled());
        assert!(!dp.is_dp_active());

        let req = DispatchRequest::new(1000, 1000);
        let mut leases = Vec::new();
        for i in 0..10 {
            let lease = dp.admit(&req).expect("admit");
            if i == 0 {
                assert_eq!(lease.mode(), DispatchMode::SingleRequest);
                assert_eq!(lease.rank(), 0);
            } else {
                assert_eq!(lease.mode(), DispatchMode::DataParallel { replica: i % 2 });
            }
            leases.push(lease);
        }

        assert!(dp.is_dp_active());
        let stats = dp.replica_stats();
        assert_eq!(stats[0].active_requests, 5);
        assert_eq!(stats[1].active_requests, 5);
        assert_eq!(stats[0].active_tokens, 5000);
        assert_eq!(stats[1].active_tokens, 5000);

        drop(leases);
        assert_eq!(dp.active_requests(), 0);
        assert!(!dp.is_dp_active());
    }

    #[test]
    fn asymmetric_3090_5090_weighted_dp_distribution() {
        let dp = asymmetric_5090_3090(1_000_000);
        let req = DispatchRequest::new(1000, 1000);

        let mut leases = Vec::with_capacity(100);
        for _ in 0..100 {
            leases.push(dp.admit(&req).expect("admit"));
        }

        let stats = dp.replica_stats();
        // 5090 (rate 66) should receive 66 requests; 3090 (rate 34) should receive 34.
        assert_eq!(stats[0].active_requests, 66);
        assert_eq!(stats[1].active_requests, 34);
        assert!(
            (stats[0].weighted_load - stats[1].weighted_load).abs() < 20.0,
            "weighted loads should balance closely: r0={} r1={}",
            stats[0].weighted_load,
            stats[1].weighted_load
        );

        drop(leases);
        assert_eq!(dp.active_requests(), 0);
    }

    #[test]
    fn prefix_cache_affinity_requires_explicit_commit_and_respects_eviction_and_cache_salt() {
        let dp = symmetric_2_gpu(100_000);

        // Seed rank 0 with a background request so rank 1 receives the salted request.
        let bg = dp
            .admit(&DispatchRequest::new(2000, 1000))
            .expect("admit bg");
        assert_eq!(bg.rank(), 0);

        let tenant_a_key = PrefixAffinityKey::new(Some("tenant-a".to_owned()), 0xABCD_1234);
        let mut seed_a = dp
            .admit(
                &DispatchRequest::new(2000, 1000).with_prefix_affinity(PrefixAffinity {
                    key: tenant_a_key.clone(),
                    prefix_tokens: 1800,
                }),
            )
            .expect("admit seed_a");
        assert_eq!(seed_a.mode(), DispatchMode::DataParallel { replica: 1 });

        // Drop bg so rank 0 is idle while rank 1 has 1500 active tokens.
        drop(bg);
        seed_a.update_load(1500, 1000).expect("update seed_a");

        // Before prefill commits (e.g., if seed_a were canceled before prefill),
        // rank 1 must NOT earn a prefix discount -> new request goes to idle rank 0!
        let before_commit = dp
            .admit(
                &DispatchRequest::new(2000, 1000).with_prefix_affinity(PrefixAffinity {
                    key: tenant_a_key.clone(),
                    prefix_tokens: 1800,
                }),
            )
            .expect("admit before commit");
        assert_eq!(
            before_commit.mode(),
            DispatchMode::DataParallel { replica: 0 },
            "uncommitted prefix must not earn a discount"
        );
        // Full 2000 tokens charged (zero discount).
        assert_eq!(dp.replica_stats()[0].active_tokens, 2000);
        drop(before_commit);

        // Once prefill commits on rank 1, tenant-a earns the 1800-token discount:
        // rank 1 projected load = (1500 + 200) / 100 = 17.0 < rank 0 (0 + 2000) / 100 = 20.0.
        seed_a.commit_prefix_cached(tenant_a_key.clone(), 1800);

        let hit_a = dp
            .admit(
                &DispatchRequest::new(2000, 1000).with_prefix_affinity(PrefixAffinity {
                    key: tenant_a_key.clone(),
                    prefix_tokens: 1800,
                }),
            )
            .expect("admit hit_a");
        assert_eq!(
            hit_a.mode(),
            DispatchMode::DataParallel { replica: 1 },
            "committed matching cache_salt + prefix_hash should route to replica 1"
        );
        // Discounted work = 2000 - 1800 = 200 tokens.
        assert_eq!(dp.replica_stats()[1].active_tokens, 1700);
        drop(hit_a);

        // Different cache_salt with the SAME prefix_hash must NOT share affinity
        // and therefore routes to idle rank 0.
        let tenant_b_key = PrefixAffinityKey::new(Some("tenant-b".to_owned()), 0xABCD_1234);
        let miss_b = dp
            .admit(
                &DispatchRequest::new(2000, 1000).with_prefix_affinity(PrefixAffinity {
                    key: tenant_b_key,
                    prefix_tokens: 1800,
                }),
            )
            .expect("admit miss_b");
        assert_eq!(
            miss_b.mode(),
            DispatchMode::DataParallel { replica: 0 },
            "different cache_salt must not inherit replica 1 affinity"
        );
        drop(miss_b);

        // After eviction on rank 1, tenant-a loses its discount and routes to idle rank 0.
        dp.evict_prefix_cached(1, &tenant_a_key);
        let after_evict = dp
            .admit(
                &DispatchRequest::new(2000, 1000).with_prefix_affinity(PrefixAffinity {
                    key: tenant_a_key,
                    prefix_tokens: 1800,
                }),
            )
            .expect("admit after evict");
        assert_eq!(
            after_evict.mode(),
            DispatchMode::DataParallel { replica: 0 },
            "evicted prefix must no longer earn a discount"
        );
    }

    #[test]
    fn canceled_before_prefill_gets_zero_prefix_discount() {
        let dp = symmetric_2_gpu(100_000);
        let key = PrefixAffinityKey::new(None, 0xCAFE_BABE);

        // Request 1 arrives on rank 0, then is canceled/dropped before prefill commits.
        let canceled = dp
            .admit(
                &DispatchRequest::new(2000, 1000).with_prefix_affinity(PrefixAffinity {
                    key: key.clone(),
                    prefix_tokens: 1900,
                }),
            )
            .expect("admit canceled");
        assert_eq!(canceled.rank(), 0);
        drop(canceled);

        // Next request with the same prefix gets zero discount (full 2000 work tokens charged).
        let next = dp
            .admit(
                &DispatchRequest::new(2000, 1000).with_prefix_affinity(PrefixAffinity {
                    key,
                    prefix_tokens: 1900,
                }),
            )
            .expect("admit next");
        assert_eq!(next.rank(), 0);
        assert_eq!(
            dp.replica_stats()[0].active_tokens,
            2000,
            "canceled-before-prefill request must not grant a prefix discount"
        );
    }

    #[test]
    fn cumulative_kv_headroom_and_growth_overflow_enforced_in_single_and_dp_modes() {
        // 1. Bounded Single mode (P = 1, capacity = 100): 60 + 60 must be rejected.
        let single = ReplicaDispatcher::new(ReplicaTopology {
            replicas: vec![ReplicaSpec {
                device_index: 0,
                throughput_rate: 100.0,
                kv_capacity_tokens: 100,
            }],
            full_model_overlap_funded: false,
        })
        .expect("valid single topology");

        let mut s1 = single
            .admit(&DispatchRequest::new(50, 60))
            .expect("first 60 fits in 100");
        assert_eq!(single.replica_stats()[0].kv_used_tokens, 60);
        assert_eq!(single.replica_stats()[0].kv_headroom_tokens, 40);

        let err = single
            .admit(&DispatchRequest::new(50, 60))
            .expect_err("second 60 must be rejected against 100 capacity");
        assert_eq!(
            err,
            DispatchError::InsufficientKvHeadroom {
                required_tokens: 60,
                max_available_tokens: 40,
            }
        );

        // Growth overflow via update_load on Single mode (60 -> 101 rejected; 60 -> 90 ok).
        let grow_err = s1
            .update_load(50, 101)
            .expect_err("growth above 100 must be rejected");
        assert_eq!(
            grow_err,
            DispatchError::InsufficientKvHeadroom {
                required_tokens: 101,
                max_available_tokens: 100,
            }
        );
        assert_eq!(single.replica_stats()[0].kv_used_tokens, 60);
        s1.update_load(50, 90).expect("growth to 90 fits");
        assert_eq!(single.replica_stats()[0].kv_used_tokens, 90);
        drop(s1);
        assert_eq!(single.replica_stats()[0].kv_used_tokens, 0);

        // 2. Multi-replica DP mode (P = 2, capacity = 100 each):
        // Fill both replicas to 60, then a third 60 must be rejected, and growth 60 -> 101 rejected.
        let dp = symmetric_2_gpu(100);
        let mut d0 = dp
            .admit(&DispatchRequest::new(50, 60))
            .expect("d0 60 on rank 0");
        let d1 = dp
            .admit(&DispatchRequest::new(50, 60))
            .expect("d1 60 on rank 1");
        assert_eq!(d0.rank(), 0);
        assert_eq!(d1.rank(), 1);

        let dp_err = dp
            .admit(&DispatchRequest::new(50, 60))
            .expect_err("60+60 > 100 on both replicas must be rejected");
        assert_eq!(
            dp_err,
            DispatchError::InsufficientKvHeadroom {
                required_tokens: 60,
                max_available_tokens: 40,
            }
        );

        let dp_grow_err = d0
            .update_load(50, 101)
            .expect_err("DP growth above 100 must be rejected");
        assert_eq!(
            dp_grow_err,
            DispatchError::InsufficientKvHeadroom {
                required_tokens: 101,
                max_available_tokens: 100,
            }
        );
        assert_eq!(dp.replica_stats()[0].kv_used_tokens, 60);
    }

    #[test]
    fn kv_headroom_fallback_and_refusal() {
        // Rank 0 is faster (66) but has small KV (2048); Rank 1 is slower (34) with larger KV (8192).
        let dp = ReplicaDispatcher::new(ReplicaTopology {
            replicas: vec![
                ReplicaSpec {
                    device_index: 0,
                    throughput_rate: 66.0,
                    kv_capacity_tokens: 2048,
                },
                ReplicaSpec {
                    device_index: 1,
                    throughput_rate: 34.0,
                    kv_capacity_tokens: 8192,
                },
            ],
            full_model_overlap_funded: true,
        })
        .expect("valid topology");

        // Fill rank 0's KV completely.
        let r0 = dp
            .admit(&DispatchRequest::new(500, 2048))
            .expect("admit r0");
        assert_eq!(r0.rank(), 0);

        // Even though rank 0 has lower weighted load for tiny requests, it has 0 KV headroom -> fallback to rank 1.
        let r1 = dp
            .admit(&DispatchRequest::new(500, 4096))
            .expect("fallback to r1");
        assert_eq!(r1.mode(), DispatchMode::DataParallel { replica: 1 });

        // Another 4096 fits on rank 1 (4096 + 4096 == 8192).
        let r2 = dp
            .admit(&DispatchRequest::new(500, 4096))
            .expect("second on r1");
        assert_eq!(r2.mode(), DispatchMode::DataParallel { replica: 1 });

        // Now both replicas have 0 KV headroom -> refusal.
        let err = dp
            .admit(&DispatchRequest::new(100, 1))
            .expect_err("must refuse when no KV headroom");
        assert_eq!(
            err,
            DispatchError::InsufficientKvHeadroom {
                required_tokens: 1,
                max_available_tokens: 0,
            }
        );

        // Releasing r0 restores 2048 tokens on rank 0 -> next admission succeeds on rank 0.
        drop(r0);
        let r3 = dp
            .admit(&DispatchRequest::new(100, 2048))
            .expect("admit after release");
        assert_eq!(r3.mode(), DispatchMode::DataParallel { replica: 0 });
    }

    #[test]
    fn seamless_single_request_to_dp_and_back_transitions() {
        let dp = symmetric_2_gpu(16_384);
        let req = DispatchRequest::new(1000, 1000);

        // 0 -> 1 active: SingleRequest mode (uses PlacementPlan per-M dispatch).
        assert!(!dp.is_dp_active());
        let l1 = dp.admit(&req).expect("admit 1");
        assert_eq!(l1.mode(), DispatchMode::SingleRequest);
        assert_eq!(dp.active_requests(), 1);
        assert!(!dp.is_dp_active());

        // 1 -> 2 active: transitions seamlessly to DataParallel (zero cross-GPU sync).
        let l2 = dp.admit(&req).expect("admit 2");
        assert_eq!(l2.mode(), DispatchMode::DataParallel { replica: 1 });
        assert_eq!(dp.active_requests(), 2);
        assert!(dp.is_dp_active());

        // 2 -> 1 active: transitions seamlessly back to SingleRequest mode.
        drop(l2);
        assert_eq!(dp.active_requests(), 1);
        assert!(!dp.is_dp_active());

        // 1 -> 0 active -> 1 active again: fresh SingleRequest on rank 0.
        drop(l1);
        assert_eq!(dp.active_requests(), 0);
        assert!(!dp.is_dp_active());

        let l3 = dp.admit(&req).expect("admit 3");
        assert_eq!(l3.mode(), DispatchMode::SingleRequest);
        assert_eq!(l3.rank(), 0);
    }
}
