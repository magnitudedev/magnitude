//! Grants: room a process's own growth draws on beside the ledger's own
//! entries, its footprint credited against it at each reading so that growth
//! is never read as others'.

use std::collections::BTreeMap;
use std::sync::Arc;

use seismic_topology::StoreIdentity;

use crate::observation::{ProcessFootprint, ProcessId};

use super::charges::Holder;
use super::state::{EntryId, State, Store};

/// The footprint of a process in a store at a reading: the one way the ledger
/// reads a process other than through its own entries.
pub trait Footprints: Send + Sync {
    fn footprint(&self, process: ProcessId, store: &StoreIdentity) -> ProcessFootprint;
}

/// A [`Footprints`] implementation that always reports
/// [`ProcessFootprint::Unobserved`] (used by isolated scripted scopes in tests
/// — never installed into the process registry).
pub struct UnobservedFootprints;

impl Footprints for UnobservedFootprints {
    fn footprint(&self, _process: ProcessId, _store: &StoreIdentity) -> ProcessFootprint {
        ProcessFootprint::Unobserved
    }
}

/// How a grant credits its attached process's footprint against the grant's
/// committed bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GrantMode {
    /// Credit the attached process's entire observed footprint (e.g. a child
    /// worker or measurement subprocess).
    WholeProcess,
    /// Credit only the process's observed footprint growth since attachment,
    /// minus bytes the ledger itself has charged in this store since
    /// attachment (e.g. in-process heap growth during search/tuning).
    DeltaAboveCharged,
}

/// A grant's process, while attached, and the footprint baseline its growth is
/// counted from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Granted {
    pub(crate) mode: GrantMode,
    pub(crate) process: Option<(ProcessId, u64, u64)>,
    /// Its footprint read unobserved once, logged then.
    pub(crate) unobserved: bool,
}

impl Granted {
    pub(crate) fn new(mode: GrantMode) -> Self {
        Self {
            mode,
            process: None,
            unobserved: false,
        }
    }
}

/// The footprints of the grants' named processes, each read once outside the
/// ledger's lock (a footprint read may be a syscall or driver query).
pub type Footprinted = BTreeMap<EntryId, ProcessFootprint>;

/// Room a process's growth draws on beside the ledger's own entries: a
/// committed entry whose process's footprint is credited against it at each
/// reading, within its bytes. Dropped, the room is free and nothing is
/// credited.
#[must_use]
pub struct Grant {
    holder: Holder,
}

impl Grant {
    /// Wrap an already-admitted grant entry's [`Holder`].
    pub(crate) fn new(holder: Holder) -> Self {
        Self { holder }
    }

    /// The entry identifier of this grant in its store.
    pub fn id(&self) -> EntryId {
        self.holder.id()
    }

    /// The store this grant belongs to.
    pub(crate) fn store(&self) -> &Arc<Store> {
        &self.holder.store
    }

    /// Name the process whose footprint the grant is credited by, from now
    /// until the grant is released.
    ///
    /// Reads the OS/driver footprint outside the store's state lock.
    ///
    /// # Panics
    /// Where it names a process while one is already named.
    pub fn attach(&self, process: ProcessId) {
        let store = self.store();
        let footprint = store.footprints.footprint(process, &store.identity);
        let mut state = store.lock();
        state.attach_grant(self.id(), process, footprint);
    }

    /// Current committed bytes held by this grant.
    pub fn bytes(&self) -> u64 {
        self.store().lock().entry(self.id()).bytes
    }

    /// Grow this grant's committed bytes to match its attached process's
    /// observed growth above baseline (never shrinking). Reads the process
    /// footprint outside the store's state lock.
    pub fn hold_growth(&self, claiming: &super::changes::Claiming) {
        let store = self.store();
        let id = self.id();
        claiming.of_scope(&store.changes);
        let process = {
            let state = store.lock();
            state.grants.get(&id).and_then(|g| g.process.map(|(p, ..)| p))
        };
        let Some(process) = process else {
            return;
        };
        let footprint = store.footprints.footprint(process, &store.identity);
        let mut footprints = Footprinted::new();
        footprints.insert(id, footprint);
        let mut state = store.lock();
        if let Some(grown) = state.grant_grown(&store.identity, id, &footprints) {
            let current = state.entry(id).bytes;
            if grown > current {
                state.resize(id, grown);
            }
        }
    }
}

impl Store {
    /// Read the footprints of every attached grant process outside the store's
    /// state lock.
    pub(crate) fn sample_footprints(&self) -> Footprinted {
        let named: Vec<(EntryId, ProcessId)> = {
            let state = self.lock();
            state
                .grants
                .iter()
                .filter_map(|(id, granted)| granted.process.map(|(process, ..)| (*id, process)))
                .collect()
        };
        named
            .into_iter()
            .map(|(id, process)| (id, self.footprints.footprint(process, &self.identity)))
            .collect()
    }
}

impl State {
    /// Attach `process` (whose baseline `footprint` was read outside the lock)
    /// to grant entry `id`.
    ///
    /// # Panics
    /// If `id` is not a recorded grant or already has an attached process.
    pub(crate) fn attach_grant(
        &mut self,
        id: EntryId,
        process: ProcessId,
        footprint: ProcessFootprint,
    ) {
        let allocated = self.allocated;
        let granted = self
            .grants
            .get_mut(&id)
            .expect("a grant is recorded as one");
        assert!(
            granted.process.is_none(),
            "invariant violated: a grant names its process twice"
        );
        granted.process = Some(match (granted.mode, footprint) {
            (GrantMode::WholeProcess, _) => (process, 0, 0),
            (GrantMode::DeltaAboveCharged, ProcessFootprint::Unobserved) => (process, 0, allocated),
            (GrantMode::DeltaAboveCharged, ProcessFootprint::Observed(bytes)) => {
                (process, bytes, allocated)
            }
        });
        self.holdings += 1;
        self.byte_holdings += 1;
    }

    /// What grant `id`'s process has grown by, its footprint read in
    /// `footprints`; none before it was named or where its footprint is
    /// unobserved.
    pub(crate) fn grant_grown(
        &mut self,
        store: &StoreIdentity,
        id: EntryId,
        footprints: &Footprinted,
    ) -> Option<u64> {
        let allocated = self.allocated;
        let granted = self
            .grants
            .get_mut(&id)
            .expect("a grant is recorded as one");
        let (process, from, charged) = granted.process?;
        let footprint = *footprints.get(&id)?;
        match footprint {
            ProcessFootprint::Observed(bytes) => Some(match granted.mode {
                GrantMode::WholeProcess => bytes,
                GrantMode::DeltaAboveCharged => bytes
                    .saturating_sub(from)
                    .saturating_sub(allocated.saturating_sub(charged)),
            }),
            ProcessFootprint::Unobserved => {
                if !std::mem::replace(&mut granted.unobserved, true) {
                    tracing::info!(
                        target: "seismic::memory",
                        ?process,
                        mode = ?granted.mode,
                        ?store,
                        "a grant's process footprint is unobserved: nothing of it is credited"
                    );
                }
                None
            }
        }
    }

    /// What the grants' processes hold of their grants at a reading: each
    /// one's growth, within its bytes. Read beside the store's own figures, it
    /// is the process's own, never others'.
    pub(crate) fn credited(
        &mut self,
        store: &StoreIdentity,
        footprints: &Footprinted,
    ) -> u64 {
        let ids: Vec<EntryId> = self.grants.keys().copied().collect();
        ids.into_iter()
            .map(|id| {
                let bytes = self.held[&id].bytes;
                self.grant_grown(store, id, footprints)
                    .map_or(0, |grown| grown.min(bytes))
            })
            .sum()
    }
}
