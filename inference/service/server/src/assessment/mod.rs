//! The automatic assessment pool: one revisioned snapshot over the current catalog and custom-model
//! sources in the service's current environment, with exact-work reconciliation, deduplication,
//! per-target deadlines, publication guards and one-attempt `Dropped` semantics. When the
//! measurement job stores this machine's measurements, every assessed model is finished again
//! under the new environment and published together in one revision.

pub mod assessor;
pub mod candidates;
pub mod catalog_kernels;
pub mod environment;
mod inspection_progress;
pub mod measurement;

use std::sync::{Arc, Mutex};

use futures_util::{StreamExt, future::BoxFuture, stream::BoxStream};
use magnitude_service_contracts::InventoryError;
use magnitude_service_contracts::models::{
    AssessmentEnvironmentId, ContextChoice, DrafterWithheldReason, ExploreCatalog, ExploreModel,
    LocalModel,
    LocalModelState, LocalModels, MeasurementState, ModelAssessment, ModelAssessmentDomainSnapshot,
    ModelAssessmentEntry, ModelAssessmentEntryState, ModelAssessmentSubject, ModelAssessments,
    ModelAssessmentsInvalidation, ModelAssessmentsSnapshot, ModelFailure as DomainModelFailure,
    ModelId, ServingProfile,
};
use magnitude_service_models::CachedModelAssessment;

use assessor::{
    AssessmentOutcome, AssessmentWork, AssessmentWorkKey, ModelAssessor, inventory_model_failure,
};
use environment::AssessmentEnvironment;
use measurement::MeasurementStatus;

use crate::device_lock::{DeviceLock, DeviceShare};

/// Bounds one target's whole attempt: material resolution and the engine's arithmetic.
const MODEL_ASSESSMENT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);
const MODEL_ASSESSMENT_SOURCE_RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(1);

/// Serializes concurrent async work per key, dropping idle gates as soon as their last holder
/// finishes.
pub(crate) struct KeyedGate<K> {
    gates: tokio::sync::Mutex<std::collections::BTreeMap<K, std::sync::Weak<tokio::sync::Mutex<()>>>>,
}

impl<K> Default for KeyedGate<K> {
    fn default() -> Self {
        Self {
            gates: tokio::sync::Mutex::new(std::collections::BTreeMap::new()),
        }
    }
}

impl<K: Ord> KeyedGate<K> {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) async fn lock(&self, key: K) -> tokio::sync::OwnedMutexGuard<()> {
        let gate = {
            let mut gates = self.gates.lock().await;
            gates.retain(|_, gate| gate.strong_count() > 0);
            if let Some(gate) = gates.get(&key).and_then(std::sync::Weak::upgrade) {
                gate
            } else {
                let gate = Arc::new(tokio::sync::Mutex::new(()));
                gates.insert(key, Arc::downgrade(&gate));
                gate
            }
        };
        gate.lock_owned().await
    }
}

/// A bounded key-value cache that evicts the oldest inserted entry when full.
pub(crate) struct BoundedMap<K, V> {
    capacity: usize,
    next_seq: u64,
    entries: std::collections::BTreeMap<K, (u64, V)>,
}

impl<K: Ord + Clone, V> BoundedMap<K, V> {
    pub(crate) fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "bounded cache capacity must be non-zero");
        Self {
            capacity,
            next_seq: 0,
            entries: std::collections::BTreeMap::new(),
        }
    }

    pub(crate) fn get(&self, key: &K) -> Option<&V> {
        self.entries.get(key).map(|(_, value)| value)
    }

    pub(crate) fn insert(&mut self, key: K, value: V) -> Option<V> {
        if !self.entries.contains_key(&key) {
            self.evict_if_full();
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.entries.insert(key, (seq, value)).map(|(_, old)| old)
    }

    pub(crate) fn get_or_insert_with(&mut self, key: K, make: impl FnOnce() -> V) -> &V {
        if !self.entries.contains_key(&key) {
            self.evict_if_full();
            let seq = self.next_seq;
            self.next_seq = self.next_seq.saturating_add(1);
            self.entries.insert(key.clone(), (seq, make()));
        }
        &self.entries.get(&key).expect("entry just inserted").1
    }

    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        self.entries.remove(key).map(|(_, value)| value)
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    fn evict_if_full(&mut self) {
        if self.entries.len() < self.capacity {
            return;
        }
        if let Some(oldest) = self
            .entries
            .iter()
            .min_by_key(|(_, (seq, _))| *seq)
            .map(|(key, _)| key.clone())
        {
            self.entries.remove(&oldest);
        }
    }
}

struct AssessmentTarget {
    entry: ModelAssessmentEntry,
    key: AssessmentWorkKey,
    work: Option<AssessmentWork>,
    drafter_withheld_reason: Option<DrafterWithheldReason>,
    context_choice: ContextChoice,
}

/// Every model to assess: all ready local models plus all not-yet-installed Explore models.
fn model_candidates(
    local_models: Vec<LocalModel>,
    hidden_models: Vec<LocalModel>,
    explore_models: Vec<ExploreModel>,
) -> Vec<(ModelAssessmentSubject, ServingProfile)> {
    let mut seen = std::collections::BTreeSet::new();
    let mut candidates = Vec::new();
    for model in &hidden_models {
        seen.insert(model.model_id.clone());
    }
    for model in local_models {
        match model.state {
            LocalModelState::Ready { model: ready, .. } => {
                seen.insert(model.model_id.clone());
                candidates.push((
                    ModelAssessmentSubject {
                        model_id: model.model_id,
                    },
                    ready.profile,
                ));
            }
            LocalModelState::Unavailable { .. } => {
                seen.insert(model.model_id.clone());
            }
            LocalModelState::NotInstalled => {}
        }
    }
    for explore in explore_models {
        if seen.insert(explore.id.clone()) {
            candidates.push((
                ModelAssessmentSubject {
                    model_id: explore.id,
                },
                explore.desired.profile,
            ));
        }
    }
    candidates
}

struct AssessmentPoolCurrent {
    snapshot: ModelAssessmentsSnapshot,
    entry_keys: std::collections::BTreeMap<ModelAssessmentSubject, AssessmentWorkKey>,
    entry_withheld:
        std::collections::BTreeMap<ModelAssessmentSubject, Option<DrafterWithheldReason>>,
    entry_context_choices: std::collections::BTreeMap<ModelAssessmentSubject, ContextChoice>,
    /// The work of every key an entry references, with its preparation: a new environment
    /// finishes each assessed model again from it.
    works: std::collections::BTreeMap<AssessmentWorkKey, AssessmentWork>,
    revalidating: std::collections::BTreeSet<ModelAssessmentSubject>,
    read_failed: bool,
}

/// The entry state of a model with `assessment` as its verdict.
fn assessed_state(
    assessment: &CachedModelAssessment,
    drafter_withheld_reason: Option<DrafterWithheldReason>,
    context_choice: ContextChoice,
) -> ModelAssessmentEntryState {
    ModelAssessmentEntryState::Assessed {
        capabilities: assessment.capabilities.clone(),
        template_fingerprint: assessment.template_fingerprint.clone(),
        fingerprint: assessment.fingerprint.clone(),
        drafter_withheld: drafter_withheld_reason.is_some(),
        context_choice,
        drafter_withheld_reason,
        profiles: vec![assessment.profile.clone()],
    }
}

fn assessment_domain_entries(domain: &ModelAssessmentDomainSnapshot) -> &[ModelAssessmentEntry] {
    match domain {
        ModelAssessmentDomainSnapshot::Available { entries, .. } => entries,
        ModelAssessmentDomainSnapshot::Pending { .. } => &[],
    }
}

impl AssessmentPoolCurrent {
    fn retained_terminal_states(
        &self,
    ) -> std::collections::BTreeMap<
        (AssessmentWorkKey, Option<DrafterWithheldReason>),
        ModelAssessmentEntryState,
    > {
        assessment_domain_entries(&self.snapshot.models)
            .iter()
            .filter(|entry| !self.revalidating.contains(&entry.subject))
            .filter_map(|entry| {
                let key = self.entry_keys.get(&entry.subject)?;
                let withheld = self
                    .entry_withheld
                    .get(&entry.subject)
                    .copied()
                    .flatten();
                Some(((key.clone(), withheld), entry.state.clone()))
            })
            .filter(|(_, state)| {
                matches!(
                    state,
                    ModelAssessmentEntryState::Assessed { .. } | ModelAssessmentEntryState::Dropped
                )
            })
            .collect()
    }

    fn replace_models(&mut self, source_revision: u64, targets: &[AssessmentTarget]) -> bool {
        let retained = self.retained_terminal_states();
        let work_by_entry = targets
            .iter()
            .map(|target| (target.entry.subject.clone(), target.key.clone()))
            .collect::<std::collections::BTreeMap<_, _>>();
        let withheld_by_entry = targets
            .iter()
            .map(|target| {
                (
                    target.entry.subject.clone(),
                    target.drafter_withheld_reason,
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let context_choices_by_entry = targets
            .iter()
            .map(|target| (target.entry.subject.clone(), target.context_choice))
            .collect::<std::collections::BTreeMap<_, _>>();
        let previous_results = assessment_domain_entries(&self.snapshot.models)
            .iter()
            .filter(|entry| matches!(entry.state, ModelAssessmentEntryState::Assessed { .. }))
            .map(|entry| (entry.subject.clone(), entry.state.clone()))
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut revalidating = std::collections::BTreeSet::new();
        let entries = targets
            .iter()
            .map(|target| {
                let mut entry = target.entry.clone();
                if let Some(state) =
                    retained.get(&(target.key.clone(), target.drafter_withheld_reason))
                {
                    entry.state = state.clone();
                } else if matches!(entry.state, ModelAssessmentEntryState::Assessing)
                    && let Some(state) = previous_results.get(&entry.subject)
                {
                    entry.state = state.clone();
                    revalidating.insert(entry.subject.clone());
                }
                entry
            })
            .collect::<Vec<_>>();
        let next = ModelAssessmentDomainSnapshot::Available {
            source_revision,
            entries,
        };
        if self.snapshot.models == next
            && self.entry_keys == work_by_entry
            && self.entry_withheld == withheld_by_entry
            && self.entry_context_choices == context_choices_by_entry
        {
            return false;
        }
        self.entry_keys = work_by_entry;
        self.entry_withheld = withheld_by_entry;
        self.entry_context_choices = context_choices_by_entry;
        self.revalidating = revalidating;
        for target in targets {
            if let Some(work) = &target.work {
                self.works
                    .entry(work.key.clone())
                    .or_insert_with(|| work.clone());
            }
        }
        self.retain_referenced_works();
        self.snapshot.models = next;
        true
    }

    fn retain_referenced_works(&mut self) {
        let referenced = self
            .entry_keys
            .values()
            .collect::<std::collections::BTreeSet<_>>();
        self.works.retain(|key, _| referenced.contains(key));
    }

    fn assessed_keys(&self) -> std::collections::BTreeSet<AssessmentWorkKey> {
        assessment_domain_entries(&self.snapshot.models)
            .iter()
            .filter(|entry| {
                matches!(entry.state, ModelAssessmentEntryState::Assessed { .. })
                    && !self.revalidating.contains(&entry.subject)
            })
            .filter_map(|entry| self.entry_keys.get(&entry.subject).cloned())
            .collect()
    }

    fn rekey_unassessed(
        &mut self,
        rekeyed: &std::collections::BTreeMap<AssessmentWorkKey, AssessmentWork>,
        assessed: &std::collections::BTreeSet<AssessmentWorkKey>,
    ) {
        for key in self.entry_keys.values_mut() {
            if assessed.contains(key) {
                continue;
            }
            if let Some(work) = rekeyed.get(key) {
                *key = work.key.clone();
            }
        }
        self.works.extend(
            rekeyed
                .iter()
                .filter(|(old, _)| !assessed.contains(*old))
                .map(|(_, work)| (work.key.clone(), work.clone())),
        );
        self.retain_referenced_works();
    }

    fn republish(
        &mut self,
        environment: &AssessmentEnvironmentId,
        measurement: MeasurementState,
        rekeyed: &std::collections::BTreeMap<AssessmentWorkKey, AssessmentWorkKey>,
        outcomes: &[AssessmentOutcome],
    ) -> AppliedAssessmentOutcome {
        let mut outcomes_by_key = std::collections::HashMap::with_capacity(outcomes.len());
        for outcome in outcomes {
            outcomes_by_key.entry(&outcome.key).or_insert(outcome);
        }
        let mut applied = AppliedAssessmentOutcome::default();
        if let ModelAssessmentDomainSnapshot::Available { entries, .. } = &mut self.snapshot.models
        {
            for entry in entries.iter_mut() {
                let Some(entry_key) = self.entry_keys.get_mut(&entry.subject) else {
                    continue;
                };
                if let Some(next_key) = rekeyed.get(&*entry_key) {
                    *entry_key = next_key.clone();
                    entry.state = ModelAssessmentEntryState::Assessing;
                }
                if let Some(outcome) = outcomes_by_key.get(&*entry_key)
                    && (matches!(entry.state, ModelAssessmentEntryState::Assessing)
                        || self.revalidating.remove(&entry.subject))
                {
                    let withheld = self
                        .entry_withheld
                        .get(&entry.subject)
                        .copied()
                        .flatten();
                    let context_choice = self
                        .entry_context_choices
                        .get(&entry.subject)
                        .copied()
                        .unwrap_or(ContextChoice::Auto);
                    apply_entry_outcome(entry, outcome, withheld, context_choice, &mut applied);
                }
            }
        }
        self.retain_referenced_works();
        applied.changed = true;
        self.snapshot.environment_id = environment.clone();
        self.snapshot.measurement = measurement;
        applied
    }

    fn set_models_pending(&mut self, source_revision: u64) -> bool {
        let next = ModelAssessmentDomainSnapshot::Pending { source_revision };
        if self.snapshot.models == next {
            return false;
        }
        self.entry_keys.clear();
        self.entry_withheld.clear();
        self.entry_context_choices.clear();
        self.revalidating.clear();
        self.retain_referenced_works();
        self.snapshot.models = next;
        true
    }

    fn settled(&self) -> bool {
        matches!(
            &self.snapshot.models,
            ModelAssessmentDomainSnapshot::Available { .. }
        ) && assessment_domain_entries(&self.snapshot.models)
            .iter()
            .all(|entry| !self.awaits_outcome(entry))
    }

    fn awaits_outcome(&self, entry: &ModelAssessmentEntry) -> bool {
        matches!(entry.state, ModelAssessmentEntryState::Assessing)
            || self.revalidating.contains(&entry.subject)
    }

    fn assessing_keys(&self) -> std::collections::HashSet<AssessmentWorkKey> {
        assessment_domain_entries(&self.snapshot.models)
            .iter()
            .filter(|entry| self.awaits_outcome(entry))
            .filter_map(|entry| self.entry_keys.get(&entry.subject).cloned())
            .collect()
    }

    fn dropped_keys(&self) -> std::collections::BTreeMap<ModelAssessmentSubject, AssessmentWorkKey> {
        assessment_domain_entries(&self.snapshot.models)
            .iter()
            .filter(|entry| matches!(entry.state, ModelAssessmentEntryState::Dropped))
            .filter_map(|entry| {
                self.entry_keys
                    .get(&entry.subject)
                    .map(|key| (entry.subject.clone(), key.clone()))
            })
            .collect()
    }

    #[cfg(test)]
    fn references_assessing(&self, key: &AssessmentWorkKey) -> bool {
        assessment_domain_entries(&self.snapshot.models)
            .iter()
            .any(|entry| {
                self.entry_keys.get(&entry.subject) == Some(key) && self.awaits_outcome(entry)
            })
    }

    #[cfg(test)]
    fn references_dropped(
        &self,
        subject: &ModelAssessmentSubject,
        key: &AssessmentWorkKey,
    ) -> bool {
        self.entry_keys.get(subject) == Some(key)
            && assessment_domain_entries(&self.snapshot.models)
                .iter()
                .any(|entry| {
                    &entry.subject == subject
                        && matches!(entry.state, ModelAssessmentEntryState::Dropped)
                })
    }

    fn apply_outcome(&mut self, outcome: &AssessmentOutcome) -> AppliedAssessmentOutcome {
        let mut applied = AppliedAssessmentOutcome::default();
        if let ModelAssessmentDomainSnapshot::Available { entries, .. } = &mut self.snapshot.models
        {
            for entry in entries.iter_mut() {
                if self.entry_keys.get(&entry.subject) == Some(&outcome.key)
                    && (matches!(entry.state, ModelAssessmentEntryState::Assessing)
                        || self.revalidating.remove(&entry.subject))
                {
                    let withheld = self
                        .entry_withheld
                        .get(&entry.subject)
                        .copied()
                        .flatten();
                    let context_choice = self
                        .entry_context_choices
                        .get(&entry.subject)
                        .copied()
                        .unwrap_or(ContextChoice::Auto);
                    apply_entry_outcome(entry, outcome, withheld, context_choice, &mut applied);
                }
            }
        }
        applied
    }
}

fn apply_entry_outcome(
    entry: &mut ModelAssessmentEntry,
    outcome: &AssessmentOutcome,
    drafter_withheld_reason: Option<DrafterWithheldReason>,
    context_choice: ContextChoice,
    applied: &mut AppliedAssessmentOutcome,
) {
    match &outcome.result {
        Ok(assessment) => {
            entry.state = assessed_state(assessment, drafter_withheld_reason, context_choice);
        }
        Err(failure) => {
            entry.state = ModelAssessmentEntryState::Dropped;
            applied
                .dropped_models
                .push((entry.subject.model_id().clone(), failure.clone()));
        }
    }
    applied.changed = true;
}

#[derive(Default)]
struct AppliedAssessmentOutcome {
    changed: bool,
    dropped_models: Vec<(ModelId, DomainModelFailure)>,
}

pub struct ManagedModelAssessments {
    assessor: Arc<ModelAssessor>,
    explore: Arc<dyn ExploreCatalog>,
    local: Arc<dyn LocalModels>,
    current: std::sync::RwLock<AssessmentPoolCurrent>,
    changes: tokio::sync::watch::Sender<u64>,
    active: Mutex<ActiveAssessments>,
    owner_task: Mutex<Option<magnitude_service_utils::owner::Owner>>,
    host: HostDevice,
}

/// The device the measurement job times, where it is the host's own cores (a CPU executor): the
/// pool's work runs on them too. On a 4-vCPU EPYC 7763 the catalog's 73 models turned a 9.6 s
/// point into 226 s, and every record the job stored then would price this machine for good. So
/// a job starts only once the pool has settled (every slice read and no entry assessing, which
/// [`Self::settled`] reports), and each later attempt, the pool's or a candidate's
/// (`candidates::ManagedModelCandidates`, whose drafter fits are worked out for minutes after a
/// start), shares the device, waiting for a running job to end rather than preempting it: a job
/// is tens of seconds, and one ended at every arrival would be measured in pieces. A GPU's points run on the GPU: the pool shares nothing with them, and is always
/// settled for them.
#[derive(Clone)]
pub struct HostDevice {
    device: Option<DeviceLock>,
    settled: Arc<tokio::sync::watch::Sender<bool>>,
}

impl HostDevice {
    /// The measured device `device`, which is the host's cores where `host` holds.
    pub fn new(device: &DeviceLock, host: bool) -> Self {
        Self {
            device: host.then(|| device.clone()),
            settled: Arc::new(tokio::sync::watch::Sender::new(!host)),
        }
    }

    /// Whether the pool has settled, as it changes: the measurement job waits for it.
    pub fn settled(&self) -> tokio::sync::watch::Receiver<bool> {
        self.settled.subscribe()
    }

    /// A share of the device for one attempt, where it is the host's cores, once no job holds
    /// it.
    async fn share(&self) -> Option<DeviceShare> {
        match &self.device {
            Some(device) => Some(device.share_after_measurement().await),
            None => None,
        }
    }

    /// Note the pool's state `current`, where the device is the host's cores.
    fn observe(&self, current: &AssessmentPoolCurrent) {
        if self.device.is_some() {
            self.settled.send_if_modified(|settled| {
                let now = current.settled();
                std::mem::replace(settled, now) != now
            });
        }
    }
}

struct ActiveAssessment {
    id: u64,
    abort: Option<magnitude_service_utils::owner::Owner>,
}

struct ActiveAssessments {
    next_id: u64,
    entries: std::collections::BTreeMap<AssessmentWorkKey, ActiveAssessment>,
    refinish_task: Option<magnitude_service_utils::owner::Owner>,
}

impl ActiveAssessments {
    fn new() -> Self {
        Self {
            next_id: 1,
            entries: std::collections::BTreeMap::new(),
            refinish_task: None,
        }
    }

    fn replace_refinish(&mut self, task: magnitude_service_utils::owner::Owner) {
        if let Some(previous) = self.refinish_task.replace(task) {
            previous.abort();
        }
    }

    fn admit(&mut self, key: AssessmentWorkKey) -> Option<u64> {
        if self.entries.contains_key(&key) {
            return None;
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.entries
            .insert(key, ActiveAssessment { id, abort: None });
        Some(id)
    }

    fn attach(
        &mut self,
        key: &AssessmentWorkKey,
        id: u64,
        abort: magnitude_service_utils::owner::Owner,
    ) -> Result<(), magnitude_service_utils::owner::Owner> {
        let Some(entry) = self.entries.get_mut(key).filter(|entry| entry.id == id) else {
            return Err(abort);
        };
        entry.abort = Some(abort);
        Ok(())
    }

    fn finish(&mut self, key: &AssessmentWorkKey, id: u64) {
        if self.entries.get(key).is_some_and(|entry| entry.id == id) {
            self.entries.remove(key);
        }
    }

    fn cancel_unreferenced(&mut self, referenced: &std::collections::BTreeSet<AssessmentWorkKey>) {
        self.entries.retain(|key, entry| {
            let keep = referenced.contains(key);
            if !keep && let Some(handle) = &entry.abort {
                handle.abort();
            }
            keep
        });
    }
}

impl ManagedModelAssessments {
    /// Start the pool in the assessor's environment, adopting each new one `measurement`
    /// brings, each attempt sharing `host`. Both source slices are `Pending` until their first
    /// read.
    pub fn start(
        assessor: Arc<ModelAssessor>,
        explore: Arc<dyn ExploreCatalog>,
        local: Arc<dyn LocalModels>,
        measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
        host: HostDevice,
    ) -> Arc<Self> {
        let (changes, _) = tokio::sync::watch::channel(0);
        let environment_id = assessor.environment().id.clone();
        let state = measurement.borrow().state.clone();
        let service = Arc::new(Self {
            assessor,
            explore,
            local,
            current: std::sync::RwLock::new(AssessmentPoolCurrent {
                snapshot: ModelAssessmentsSnapshot {
                    revision: 0,
                    environment_id,
                    models: ModelAssessmentDomainSnapshot::Pending { source_revision: 0 },
                    measurement: state,
                },
                entry_keys: std::collections::BTreeMap::new(),
                entry_withheld: std::collections::BTreeMap::new(),
                entry_context_choices: std::collections::BTreeMap::new(),
                works: std::collections::BTreeMap::new(),
                revalidating: std::collections::BTreeSet::new(),
                read_failed: false,
            }),
            changes,
            active: Mutex::new(ActiveAssessments::new()),
            owner_task: Mutex::new(None),
            host,
        });
        let owner = Arc::clone(&service);
        let task = magnitude_service_utils::owner::spawn("the assessment pool", async move { owner.run(measurement).await });
        *service.owner_task.lock().expect("assessment owner lock poisoned") = Some(task);
        service
    }

    /// Stop the assessment pool and cancel all in-flight assessment tasks.
    pub fn shutdown(&self) {
        if let Some(task) = self.owner_task.lock().expect("assessment owner lock poisoned").take() {
            task.abort();
        }
        let mut active = self.active.lock().expect("active assessments lock poisoned");
        active.cancel_unreferenced(&std::collections::BTreeSet::new());
        if let Some(refinish) = active.refinish_task.take() {
            refinish.abort();
        }
        drop(active);
        self.assessor.release_caches();
    }

    fn publish(&self, mutate: impl FnOnce(&mut AssessmentPoolCurrent) -> bool) -> bool {
        let mut current = self
            .current
            .write()
            .expect("assessment state lock poisoned");
        let was_settled = current.settled();
        if !mutate(&mut current) {
            return false;
        }
        current.snapshot.revision = current.snapshot.revision.saturating_add(1);
        let revision = current.snapshot.revision;
        let now_settled = current.settled();
        self.host.observe(&current);
        drop(current);
        if !was_settled && now_settled {
            self.assessor.release_caches();
        }
        self.changes.send_replace(revision);
        true
    }

    fn target_entry(
        &self,
        subject: ModelAssessmentSubject,
        profile: ServingProfile,
        dropped: &std::collections::BTreeMap<ModelAssessmentSubject, AssessmentWorkKey>,
    ) -> AssessmentTarget {
        let drafter_withheld_reason = self
            .assessor
            .model_drafter_withheld_reason(subject.model_id());
        let context_choice = self.assessor.model_context_choice(subject.model_id());
        let unresolved_key = AssessmentWorkKey(
            serde_json::to_string(&(&subject, &profile, "unresolved"))
                .expect("assessment target identity is serializable"),
        );
        if dropped.get(&subject) == Some(&unresolved_key) {
            return AssessmentTarget {
                entry: ModelAssessmentEntry {
                    subject,
                    state: ModelAssessmentEntryState::Dropped,
                },
                key: unresolved_key,
                work: None,
                drafter_withheld_reason,
                context_choice,
            };
        }
        if self.assessor.awaits_drafter_fit(&subject) {
            return AssessmentTarget {
                key: AssessmentWorkKey(
                    serde_json::to_string(&(
                        &subject,
                        &profile,
                        context_choice,
                        "awaiting drafter fit",
                    ))
                    .expect("assessment target identity is serializable"),
                ),
                entry: ModelAssessmentEntry {
                    subject,
                    state: ModelAssessmentEntryState::Assessing,
                },
                work: None,
                drafter_withheld_reason,
                context_choice,
            };
        }
        let environment = self.assessor.environment();
        match self.assessor.configuration_for(&subject) {
            Ok(configuration) => {
                let work =
                    ModelAssessor::work_for(&environment, configuration, profile, context_choice);
                AssessmentTarget {
                    entry: ModelAssessmentEntry {
                        subject,
                        state: ModelAssessmentEntryState::Assessing,
                    },
                    key: work.key.clone(),
                    work: Some(work),
                    drafter_withheld_reason,
                    context_choice,
                }
            }
            Err(InventoryError::ModelUnsupported { message, reasons }) => AssessmentTarget {
                key: AssessmentWorkKey(
                    serde_json::to_string(&(&subject, &profile, "refused"))
                        .expect("assessment target identity is serializable"),
                ),
                entry: ModelAssessmentEntry {
                    subject,
                    state: assessed_state(
                        &assessor::refused_assessment(reasons, message),
                        None,
                        context_choice,
                    ),
                },
                work: None,
                drafter_withheld_reason: None,
                context_choice,
            },
            Err(error) => {
                let failure = inventory_model_failure(error);
                tracing::warn!(
                    model.id = %subject.model_id().as_str(),
                    failure.code = %failure.code,
                    failure.message = %failure.message,
                    "model assessment dropped"
                );
                AssessmentTarget {
                    entry: ModelAssessmentEntry {
                        subject,
                        state: ModelAssessmentEntryState::Dropped,
                    },
                    key: unresolved_key,
                    work: None,
                    drafter_withheld_reason,
                    context_choice,
                }
            }
        }
    }

    async fn reconcile_models(self: &Arc<Self>) -> Result<(), InventoryError> {
        let local = self.local.list_local().await?;
        if !local.reconciliation_complete {
            self.publish(|current| current.set_models_pending(local.revision));
            self.cancel_unreferenced();
            return Ok(());
        }
        let explore = self.explore.explore().await?;
        let dropped = self
            .current
            .read()
            .expect("assessment state lock poisoned")
            .dropped_keys();
        let targets = model_candidates(local.models, local.hidden, explore.models)
            .into_iter()
            .map(|(subject, profile)| self.target_entry(subject, profile, &dropped))
            .collect::<Vec<_>>();
        let work = targets
            .iter()
            .filter_map(|target| target.work.clone())
            .collect::<Vec<_>>();
        self.publish(|current| current.replace_models(local.revision, &targets));
        self.cancel_unreferenced();
        self.schedule(work);
        Ok(())
    }

    async fn read_source(self: &Arc<Self>) {
        let read = self.reconcile_models().await;
        let mut current = self
            .current
            .write()
            .expect("assessment state lock poisoned");
        match read {
            Ok(()) => current.read_failed = false,
            Err(error) => {
                tracing::warn!(%error, "model assessment source read failed");
                current.read_failed = true;
            }
        }
    }

    fn schedule(self: &Arc<Self>, work: Vec<AssessmentWork>) {
        if work.is_empty() {
            return;
        }
        let assessing = self
            .current
            .read()
            .expect("assessment state lock poisoned")
            .assessing_keys();
        for item in work {
            if !assessing.contains(&item.key) {
                continue;
            }
            let mut active = self.active.lock().expect("assessment owner lock poisoned");
            let Some(active_id) = active.admit(item.key.clone()) else {
                continue;
            };
            drop(active);
            let service = Arc::clone(self);
            let task_key = item.key.clone();
            let runner_key = task_key.clone();
            let abort = magnitude_service_utils::owner::spawn("an assessment attempt", async move {
                if let Some(outcome) = service.attempt(item).await {
                    service.publish_outcome(outcome);
                }
                let mut active = service
                    .active
                    .lock()
                    .expect("assessment owner lock poisoned");
                active.finish(&runner_key, active_id);
            });
            let mut active = self.active.lock().expect("assessment owner lock poisoned");
            if let Err(abort) = active.attach(&task_key, active_id, abort) {
                abort.abort();
            }
        }
    }

    /// One attempt at `item` within the shared background concurrency cap and the target
    /// deadline, sharing the host's device where it is measured; `None` when the pool is closing.
    async fn attempt(&self, item: AssessmentWork) -> Option<AssessmentOutcome> {
        let _permit = self.assessor.acquire_background_permit().await?;
        self.run_attempt(item).await
    }

    /// Execute one assessment attempt (after admission / concurrency control), sharing the host's
    /// device where it is measured.
    async fn run_attempt(&self, item: AssessmentWork) -> Option<AssessmentOutcome> {
        let _share = self.host.share().await;
        let key = item.key.clone();
        Some(
            tokio::time::timeout(MODEL_ASSESSMENT_TIMEOUT, self.assessor.assess(item))
                .await
                .unwrap_or_else(|_| {
                    Err(InventoryError::ModelOperation {
                        code: "assessment_deadline".to_owned(),
                        message: "model assessment target deadline expired".to_owned(),
                        retryable: true,
                    })
                })
                .unwrap_or_else(|error| AssessmentOutcome {
                    key,
                    result: Err(inventory_model_failure(error)),
                }),
        )
    }

    /// Adopt what the measurement job reports (`measurement`'s current status): its state, and
    /// a new environment when its measurements change the current one.
    fn adopt_measurement(
        self: &Arc<Self>,
        measurement: &mut tokio::sync::watch::Receiver<MeasurementStatus>,
    ) {
        let status = measurement.borrow_and_update().clone();
        match self.assessor.adopt(status.measurements) {
            Some(environment) => self.adopt_environment(environment, measurement.clone()),
            None => {
                self.publish(|current| {
                    let changed = current.snapshot.measurement != status.state;
                    current.snapshot.measurement = status.state;
                    changed
                });
            }
        }
    }

    /// Move the pool to `environment`: work not yet assessed moves at once, and every assessed
    /// model is finished again in it ([`Self::refinish`]): arithmetic over its preparation, which
    /// every environment of one structure shares.
    fn adopt_environment(
        self: &Arc<Self>,
        environment: Arc<AssessmentEnvironment>,
        measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
    ) {
        let (rekeyed, assessed) = {
            let mut current = self
                .current
                .write()
                .expect("assessment state lock poisoned");
            let rekeyed = current
                .works
                .iter()
                .map(|(key, work)| {
                    let next = ModelAssessor::work_for(
                        &environment,
                        work.configuration.clone(),
                        work.profile.profile.clone(),
                        work.profile.context_choice,
                    );
                    (key.clone(), next)
                })
                .collect::<std::collections::BTreeMap<_, _>>();
            let assessed = current.assessed_keys();
            current.rekey_unassessed(&rekeyed, &assessed);
            (rekeyed, assessed)
        };
        self.cancel_unreferenced();
        let unassessed = rekeyed
            .iter()
            .filter(|(old, _)| !assessed.contains(*old))
            .map(|(_, work)| work.clone())
            .collect();
        let refinished = rekeyed
            .into_iter()
            .filter(|(old, _)| assessed.contains(old))
            .collect::<std::collections::BTreeMap<_, _>>();
        self.refinish(environment, refinished, measurement);
        self.schedule(unassessed);
    }

    /// Finish each assessed model's work in `environment` again (`refinished`, by the key its
    /// entry has now) on a task of its own, off the run loop. Its results are published together
    /// with `measurement`'s state then in one revision, never passing back through `Assessing`,
    /// unless the environment has moved on by then: the next one finishes them again.
    fn refinish(
        self: &Arc<Self>,
        environment: Arc<AssessmentEnvironment>,
        refinished: std::collections::BTreeMap<AssessmentWorkKey, AssessmentWork>,
        measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
    ) {
        let service = Arc::clone(self);
        let handle = magnitude_service_utils::owner::spawn("an assessment refinish", async move {
            // Share the assessor's bounded background permit pool with unassessed preparations
            // and Explore drafter fits so environment adoption never fans out across >cap tasks.
            let concurrency = service.assessor.background_concurrency();
            let outcomes = futures_util::stream::iter(refinished.values().cloned())
                .map(|work| {
                    let service = Arc::clone(&service);
                    async move { service.attempt(work).await }
                })
                .buffer_unordered(concurrency)
                .collect::<Vec<_>>()
                .await;
            let Some(outcomes) = outcomes.into_iter().collect::<Option<Vec<_>>>() else {
                return;
            };
            let mut current = service
                .current
                .write()
                .expect("assessment state lock poisoned");
            // The environment moved on while these were finished: its own adoption finishes
            // the assessed models again.
            if service.assessor.environment().id != environment.id {
                return;
            }
            let keys = refinished
                .iter()
                .map(|(old, work)| (old.clone(), work.key.clone()))
                .collect();
            current.works.extend(
                refinished
                    .into_values()
                    .map(|work| (work.key.clone(), work)),
            );
            let state = measurement.borrow().state.clone();
            let applied = current.republish(&environment.id, state, &keys, &outcomes);
            current.snapshot.revision = current.snapshot.revision.saturating_add(1);
            let revision = current.snapshot.revision;
            let now_settled = current.settled();
            service.host.observe(&current);
            drop(current);
            if now_settled {
                service.assessor.release_caches();
            }
            log_dropped_models(applied.dropped_models);
            service.changes.send_replace(revision);
        });
        self.active
            .lock()
            .expect("assessment owner lock poisoned")
            .replace_refinish(handle);
    }

    fn publish_outcome(&self, outcome: AssessmentOutcome) {
        let mut current = self
            .current
            .write()
            .expect("assessment state lock poisoned");
        let was_settled = current.settled();
        let applied = current.apply_outcome(&outcome);
        if !applied.changed {
            return;
        }
        current.snapshot.revision = current.snapshot.revision.saturating_add(1);
        let revision = current.snapshot.revision;
        let now_settled = current.settled();
        self.host.observe(&current);
        drop(current);
        if !was_settled && now_settled {
            self.assessor.release_caches();
        }
        log_dropped_models(applied.dropped_models);
        self.changes.send_replace(revision);
    }

    fn cancel_unreferenced(&self) {
        let referenced = {
            let current = self.current.read().expect("assessment state lock poisoned");
            current
                .entry_keys
                .values()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>()
        };
        let mut active = self.active.lock().expect("assessment owner lock poisoned");
        active.cancel_unreferenced(&referenced);
    }

    async fn run(
        self: Arc<Self>,
        mut measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
    ) {
        let mut discovered = self.local.watch_local().skip(1);
        self.adopt_measurement(&mut measurement);
        self.read_source().await;
        let mut source_retry = tokio::time::interval(MODEL_ASSESSMENT_SOURCE_RETRY_DELAY);
        source_retry.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        source_retry.tick().await;
        let mut reporting = true;
        loop {
            tokio::select! {
                event = discovered.next() => match event {
                    Some(_) => self.read_source().await,
                    None => return,
                },
                changed = measurement.changed(), if reporting => match changed {
                    Ok(()) => self.adopt_measurement(&mut measurement),
                    Err(_) => reporting = false,
                },
                _ = source_retry.tick() => {
                    let failed = self
                        .current
                        .read()
                        .expect("assessment state lock poisoned")
                        .read_failed;
                    if failed {
                        self.read_source().await;
                    }
                },
            }
        }
    }
}

impl ModelAssessments for ManagedModelAssessments {
    fn snapshot(&self) -> BoxFuture<'_, Result<ModelAssessmentsSnapshot, InventoryError>> {
        Box::pin(async {
            Ok(self
                .current
                .read()
                .map_err(|_| InventoryError::Internal("assessment state lock poisoned".to_owned()))?
                .snapshot
                .clone())
        })
    }

    fn watch(&self) -> BoxStream<'static, ModelAssessmentsInvalidation> {
        let receiver = self.changes.subscribe();
        let initial = self
            .current
            .read()
            .map(|state| state.snapshot.revision)
            .unwrap_or_default();
        let changes = futures_util::stream::unfold(receiver, |mut receiver| async move {
            receiver.changed().await.ok()?;
            let revision = *receiver.borrow_and_update();
            Some((ModelAssessmentsInvalidation { revision }, receiver))
        });
        Box::pin(
            futures_util::stream::once(async move {
                ModelAssessmentsInvalidation { revision: initial }
            })
            .chain(changes),
        )
    }
}

fn log_dropped_models(dropped: Vec<(ModelId, DomainModelFailure)>) {
    for (model_id, failure) in dropped {
        tracing::warn!(
            model.id = %model_id.as_str(),
            failure.code = %failure.code,
            failure.message = %failure.message,
            "model assessment dropped"
        );
    }
}

/// Bounded concurrency for background model assessment and candidate/drafter fit loops, derived
/// from [`crate::machine_budget::MachineBudget::service_split`] so concurrent blocking assessments
/// plus `seismic-pool` helper threads never exceed `Duty::Background` (`(quota / 3).clamp(1, 4)`).
pub(crate) fn background_assessment_concurrency_for(quota: usize) -> usize {
    let quota = std::num::NonZeroUsize::new(quota).unwrap_or(std::num::NonZeroUsize::MIN);
    crate::machine_budget::MachineBudget::for_quota(quota)
        .service_split()
        .assessment_concurrency
        .get()
}

pub(crate) fn background_assessment_concurrency() -> usize {
    crate::machine_budget::MachineBudget::host()
        .service_split()
        .assessment_concurrency
        .get()
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_service_contracts::models::{
        ModelPackageId, ModelServingConfiguration, ServableModelBundle,
    };
    use std::path::PathBuf;

    fn test_configuration(model_id: &str) -> ModelServingConfiguration {
        ModelServingConfiguration {
            bundle: ServableModelBundle::Standalone {
                package: magnitude_service_contracts::models::ModelPackage {
                    id: ModelPackageId(format!("package:{model_id}")),
                    source: magnitude_service_contracts::models::ModelPackageSource::Local {
                        path: PathBuf::from(format!("/test/{model_id}.gguf")),
                    },
                    files: Vec::new(),
                    relationships: Vec::new(),
                    properties: magnitude_service_contracts::models::ModelPackageProperties {
                        format: "gguf".to_owned(),
                        quantization: "f16".to_owned(),
                        quantization_name: "F16".to_owned(),
                        architecture: "test".to_owned(),
                        maximum_context_length: Some(8_192),
                        intrinsic_model_id: Some(model_id.to_owned()),
                        intrinsic_quality_id: None,
                    },
                },
            },
            profile: magnitude_service_contracts::models::ServingProfile {
                context_length: 8_192,
            },
        }
    }

    fn assessment_subject(
        base: &str,
    ) -> magnitude_service_contracts::models::ModelAssessmentSubject {
        magnitude_service_contracts::models::ModelAssessmentSubject {
            model_id: format!("hf:test/{base}/{base}-q4.gguf")
                .parse()
                .expect("model ID"),
        }
    }

    /// A target being assessed under `key`. Its work is the pool's to run, which these tests
    /// do not.
    fn assessment_target(
        subject: magnitude_service_contracts::models::ModelAssessmentSubject,
        key: &str,
    ) -> AssessmentTarget {
        AssessmentTarget {
            entry: ModelAssessmentEntry {
                subject,
                state: ModelAssessmentEntryState::Assessing,
            },
            key: AssessmentWorkKey(key.to_owned()),
            work: None,
            drafter_withheld_reason: None,
            context_choice: ContextChoice::Auto,
        }
    }

    /// Where the measured device is the host's cores, an attempt's share keeps a job from taking
    /// it, and waits for one that holds it to end without preempting it; where it is not, an
    /// attempt shares nothing.
    #[tokio::test(start_paused = true)]
    async fn attempts_share_the_host_cores_with_the_measurement_job() {
        let device = DeviceLock::default();
        let share = HostDevice::new(&device, true).share().await;
        assert!(share.is_some());
        assert!(device.try_job().is_none());
        drop(share);
        let mut job = device.try_job().unwrap();
        let host = HostDevice::new(&device, true);
        let waiting = tokio::spawn(async move { host.share().await.is_some() });
        tokio::select! {
            () = job.preempted() => panic!("an attempt preempted the job"),
            () = tokio::time::sleep(std::time::Duration::from_secs(60)) => {}
        }
        assert!(!waiting.is_finished());
        drop(job);
        assert!(waiting.await.unwrap());
        assert!(HostDevice::new(&device, false).share().await.is_none());
        assert!(device.try_job().is_some());
    }

    /// The pool settles for the job once every slice is read and no entry is assessing; a GPU's
    /// job never waits for it.
    #[test]
    fn the_pool_settles_once_nothing_is_assessing() {
        let device = DeviceLock::default();
        let host = HostDevice::new(&device, true);
        let settled = host.settled();
        let mut current = assessment_pool_current();
        host.observe(&current);
        assert!(!*settled.borrow(), "slices unread");
        let subject = assessment_subject("a");
        current.replace_models(1, &[assessment_target(subject.clone(), "work-a")]);
        host.observe(&current);
        assert!(!*settled.borrow(), "an entry assessing");
        current.apply_outcome(&AssessmentOutcome {
            key: AssessmentWorkKey("work-a".to_owned()),
            result: Ok(fits(
                &subject,
                magnitude_service_contracts::models::ModelPerformance::Pending,
            )),
        });
        host.observe(&current);
        assert!(*settled.borrow());
        assert!(*HostDevice::new(&device, false).settled().borrow());
    }

    fn assessment_pool_current() -> AssessmentPoolCurrent {
        AssessmentPoolCurrent {
            snapshot: ModelAssessmentsSnapshot {
                revision: 0,
                environment_id: AssessmentEnvironmentId("test-environment".to_owned()),
                models: ModelAssessmentDomainSnapshot::Pending { source_revision: 0 },
                measurement: MeasurementState::Unmeasured,
            },
            entry_keys: std::collections::BTreeMap::new(),
            entry_withheld: std::collections::BTreeMap::new(),
            entry_context_choices: std::collections::BTreeMap::new(),
            works: std::collections::BTreeMap::new(),
            revalidating: std::collections::BTreeSet::new(),
            read_failed: false,
        }
    }

    fn fits(
        subject: &ModelAssessmentSubject,
        performance: magnitude_service_contracts::models::ModelPerformance,
    ) -> CachedModelAssessment {
        let profile = test_configuration(subject.model_id().as_str()).profile;
        CachedModelAssessment {
            capabilities: magnitude_service_contracts::models::ModelCapabilities {
                vision: false,
                tools: false,
                structured_output: false,
                reasoning: magnitude_service_contracts::models::ModelReasoningCapabilities {
                    supported: false,
                    efforts: Vec::new(),
                    default_effort: None,
                },
            },
            template_fingerprint: String::new(),
            fingerprint: None,
            profile: ModelAssessment::Fits {
                served: profile.clone(),
                profile,
                assessment_id: magnitude_service_contracts::models::ModelAssessmentId(
                    "assessment".to_owned(),
                ),
                memory: Vec::new(),
                memory_breakdown: magnitude_service_contracts::models::MemoryBreakdown {
                    weights_bytes: 0,
                    context_bytes: 0,
                    overhead_bytes: 0,
                },
                placement: magnitude_service_contracts::models::ModelPlacement {
                    device_bytes: 0,
                    host_bytes: 0,
                    disk_bytes: 0,
                    lookup_disk_bytes: 0,
                    mesh: None,
                },
                residency: magnitude_service_contracts::models::ModelResidency::Resident {
                    performance,
                },
                projector: magnitude_service_contracts::models::ProjectorVerdict::None,
                drafter: magnitude_service_contracts::models::DrafterVerdict::None,
            },
        }
    }

    /// Measurements arriving finish every assessed model again and publish them all, with the
    /// new environment and the job's state, as one change: no entry shows `Assessing`, and each
    /// carries its estimate.
    #[test]
    fn arriving_measurements_republish_every_assessed_model_at_once() {
        use magnitude_service_contracts::models::{
            ModelPerformance, ModelResidency, PerformanceEvidence,
        };
        let subjects = ["first", "second"].map(assessment_subject);
        let mut current = assessment_pool_current();
        current.replace_models(
            1,
            &[
                assessment_target(subjects[0].clone(), "first-pending"),
                assessment_target(subjects[1].clone(), "second-pending"),
            ],
        );
        for (subject, key) in subjects.iter().zip(["first-pending", "second-pending"]) {
            current.apply_outcome(&AssessmentOutcome {
                key: AssessmentWorkKey(key.to_owned()),
                result: Ok(fits(subject, ModelPerformance::Pending)),
            });
        }
        let assessed = current.assessed_keys();
        assert_eq!(assessed.len(), 2);
        let estimated = ModelPerformance::Estimated {
            samples: vec![PerformanceEvidence {
                context_tokens: 8_192,
                estimated_tokens_per_second: 40.0,
            }],
        };
        let key = |key: &str| AssessmentWorkKey(key.to_owned());
        let rekeyed = [
            (key("first-pending"), key("first-measured")),
            (key("second-pending"), key("second-measured")),
        ]
        .into_iter()
        .collect();
        let outcomes = subjects
            .iter()
            .zip(["first-measured", "second-measured"])
            .map(|(subject, key)| AssessmentOutcome {
                key: AssessmentWorkKey(key.to_owned()),
                result: Ok(fits(subject, estimated.clone())),
            })
            .collect::<Vec<_>>();
        let measured = AssessmentEnvironmentId("measured-environment".to_owned());
        let applied = current.republish(&measured, MeasurementState::Measured, &rekeyed, &outcomes);
        assert!(applied.changed);
        assert_eq!(current.snapshot.environment_id, measured);
        assert_eq!(current.snapshot.measurement, MeasurementState::Measured);
        let ModelAssessmentDomainSnapshot::Available { entries, .. } = &current.snapshot.models
        else {
            panic!("the models slice is available")
        };
        for entry in entries {
            assert!(matches!(
                &entry.state,
                ModelAssessmentEntryState::Assessed { profiles, .. }
                    if matches!(profiles.as_slice(), [ModelAssessment::Fits {
                        residency: ModelResidency::Resident { performance },
                        ..
                    }] if *performance == estimated)
            ));
        }
        assert!(
            current
                .assessed_keys()
                .iter()
                .all(|key| key.0.ends_with("-measured"))
        );
    }

    /// QA: once measurements arrived, a change to the local models read before the assessed
    /// models were finished again in the new environment sent every one of them back to
    /// `Assessing`, so a finished catalog showed its assessment progress again from the start.
    /// An assessed model keeps its result until its result in the new environment lands.
    #[test]
    fn a_source_read_while_measurements_land_keeps_every_assessed_model() {
        use magnitude_service_contracts::models::{ModelPerformance, PerformanceEvidence};
        let subject = assessment_subject("refinished");
        let mut current = assessment_pool_current();
        current.replace_models(1, &[assessment_target(subject.clone(), "pending")]);
        current.apply_outcome(&AssessmentOutcome {
            key: AssessmentWorkKey("pending".to_owned()),
            result: Ok(fits(&subject, ModelPerformance::Pending)),
        });
        let catalog = seismic::Devices::discover(&[]).expect("device catalog");
        let structure = magnitude_engine::assessment::AssessmentStructure::discover(
            &catalog,
            magnitude_executor::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
            None,
            magnitude_executor::platform::ReleaseRate::of_machine(None),
            environment::serving_policy(),
            magnitude_engine::options::standard_service_limits(),
        )
        .expect("the CPU backend is selectable");
        let environment = Arc::new(
            AssessmentEnvironment::new(
                Arc::new(structure),
                magnitude_engine::assessment::Measurements::Pending(
                    magnitude_executor::assessment::PendingPrices::standing(
                        magnitude_executor::assessment::PointRequest::Costs(magnitude_executor::assessment::CostWalk::Required),
                    ),
                ),
            )
            .expect("the CPU environment"),
        );
        let configuration = test_configuration(subject.model_id().as_str());
        let profile = configuration.profile.clone();
        let work = ModelAssessor::work_for(
            &environment,
            configuration,
            profile,
            magnitude_service_contracts::models::ContextChoice::Auto,
        );
        let measured = work.key.clone();
        let pending = AssessmentWorkKey("pending".to_owned());
        let assessed = current.assessed_keys();
        current.rekey_unassessed(&[(pending.clone(), work)].into_iter().collect(), &assessed);
        current.replace_models(2, &[assessment_target(subject.clone(), &measured.0)]);
        assert!(
            matches!(
                &current.snapshot.models,
                ModelAssessmentDomainSnapshot::Available { entries, .. }
                    if matches!(entries.as_slice(), [ModelAssessmentEntry {
                        state: ModelAssessmentEntryState::Assessed { .. }, ..
                    }])
            ),
            "the read keeps the assessed result"
        );
        assert!(current.references_assessing(&measured));
        let estimated = ModelPerformance::Estimated {
            samples: vec![PerformanceEvidence {
                context_tokens: 8_192,
                estimated_tokens_per_second: 40.0,
            }],
        };
        current.republish(
            &environment.id,
            MeasurementState::Measured,
            &[(pending, measured.clone())].into_iter().collect(),
            &[AssessmentOutcome {
                key: measured.clone(),
                result: Ok(fits(&subject, estimated.clone())),
            }],
        );
        assert_eq!(current.entry_keys.get(&subject), Some(&measured));
        assert!(matches!(
            &current.snapshot.models,
            ModelAssessmentDomainSnapshot::Available { entries, .. }
                if matches!(entries.as_slice(), [ModelAssessmentEntry {
                    state: ModelAssessmentEntryState::Assessed { profiles, .. }, ..
                }] if matches!(profiles.as_slice(), [ModelAssessment::Fits {
                    residency: magnitude_service_contracts::models::ModelResidency::Resident { performance },
                    ..
                }] if *performance == estimated))
        ));
    }

    /// QA: once a model's target changes (e.g. drafter withheld), its new configuration is a new
    /// target, and it keeps its result while its new target is assessed.
    #[test]
    fn a_model_whose_target_changes_keeps_its_result_until_the_new_one_lands() {
        use magnitude_service_contracts::models::{ModelPerformance, PerformanceEvidence};
        let subject = assessment_subject("redrafted");
        let mut current = assessment_pool_current();
        current.replace_models(1, &[assessment_target(subject.clone(), "with-drafter")]);
        current.apply_outcome(&AssessmentOutcome {
            key: AssessmentWorkKey("with-drafter".to_owned()),
            result: Ok(fits(&subject, ModelPerformance::Pending)),
        });
        let plain = AssessmentWorkKey("plain".to_owned());
        assert!(current.replace_models(2, &[assessment_target(subject.clone(), &plain.0)]));
        let entry_state = |current: &AssessmentPoolCurrent| match &current.snapshot.models {
            ModelAssessmentDomainSnapshot::Available { entries, .. } => entries[0].state.clone(),
            ModelAssessmentDomainSnapshot::Pending { .. } => {
                panic!("the models slice is available")
            }
        };
        assert!(matches!(
            entry_state(&current),
            ModelAssessmentEntryState::Assessed { profiles, .. }
                if matches!(profiles.as_slice(), [ModelAssessment::Fits {
                    residency: magnitude_service_contracts::models::ModelResidency::Resident {
                        performance: ModelPerformance::Pending,
                    },
                    ..
                }])
        ));
        assert!(
            current.references_assessing(&plain),
            "the new target is scheduled"
        );
        assert!(
            current.assessed_keys().is_empty(),
            "no environment finishes the old result again"
        );
        let estimated = ModelPerformance::Estimated {
            samples: vec![PerformanceEvidence {
                context_tokens: 8_192,
                estimated_tokens_per_second: 40.0,
            }],
        };
        assert!(
            current
                .apply_outcome(&AssessmentOutcome {
                    key: plain.clone(),
                    result: Ok(fits(&subject, estimated.clone())),
                })
                .changed
        );
        assert!(matches!(
            entry_state(&current),
            ModelAssessmentEntryState::Assessed { profiles, .. }
                if matches!(profiles.as_slice(), [ModelAssessment::Fits {
                    residency: magnitude_service_contracts::models::ModelResidency::Resident { performance },
                    ..
                }] if *performance == estimated)
        ));
        assert!(!current.references_assessing(&plain));
        assert_eq!(
            current.assessed_keys().into_iter().collect::<Vec<_>>(),
            vec![plain]
        );
    }

    fn assessment_failure() -> DomainModelFailure {
        DomainModelFailure {
            code: "assessment_failed".to_owned(),
            message: "assessment failure".to_owned(),
            retryable: true,
        }
    }

    #[test]
    fn assessment_pool_replaces_equal_visible_state_when_exact_work_changes() {
        let subject = assessment_subject("pool-identity");
        let mut current = assessment_pool_current();
        assert!(current.replace_models(1, &[assessment_target(subject.clone(), "old")]));
        assert!(current.replace_models(1, &[assessment_target(subject.clone(), "new")]));
        assert_eq!(
            current.entry_keys.get(&subject),
            Some(&AssessmentWorkKey("new".to_owned()))
        );
    }

    #[test]
    fn assessment_pool_ignores_completion_for_superseded_exact_work() {
        let subject = assessment_subject("pool-stale");
        let mut current = assessment_pool_current();
        current.replace_models(1, &[assessment_target(subject.clone(), "old")]);
        current.replace_models(2, &[assessment_target(subject, "new")]);
        assert!(
            !current
                .apply_outcome(&AssessmentOutcome {
                    key: AssessmentWorkKey("old".to_owned()),
                    result: Err(assessment_failure()),
                })
                .changed
        );
        assert!(current.references_assessing(&AssessmentWorkKey("new".to_owned())));
    }

    #[test]
    fn assessment_pool_drops_failures_without_retrying_the_same_work() {
        let subject = assessment_subject("pool-drop");
        let key = AssessmentWorkKey("drop".to_owned());
        let mut current = assessment_pool_current();
        current.replace_models(1, &[assessment_target(subject.clone(), "drop")]);
        assert!(
            current
                .apply_outcome(&AssessmentOutcome {
                    key: key.clone(),
                    result: Err(assessment_failure()),
                })
                .changed
        );
        assert!(!current.references_assessing(&key));
        current.replace_models(1, &[assessment_target(subject, "drop")]);
        assert!(!current.references_assessing(&key));
    }

    #[test]
    fn an_unsupported_model_is_assessed_as_unsupported() {
        let subject = assessment_subject("pool-unsupported");
        let failure = DomainModelFailure {
            code: "unsupported".to_owned(),
            message: "`routed_output` has no admissible metal configuration".to_owned(),
            retryable: false,
        };
        let mut current = assessment_pool_current();
        current.replace_models(1, &[assessment_target(subject.clone(), "unsupported")]);
        current.apply_outcome(&AssessmentOutcome {
            key: AssessmentWorkKey("unsupported".to_owned()),
            result: Ok(CachedModelAssessment {
                capabilities: magnitude_service_contracts::models::ModelCapabilities {
                    vision: false,
                    tools: false,
                    structured_output: false,
                    reasoning: magnitude_service_contracts::models::ModelReasoningCapabilities {
                        supported: false,
                        efforts: Vec::new(),
                        default_effort: None,
                    },
                },
                template_fingerprint: String::new(),
                fingerprint: None,
                profile: ModelAssessment::Unsupported {
                    profile: Some(test_configuration(subject.model_id().as_str()).profile),
                    reasons: Vec::new(),
                    detail: failure.message.clone(),
                },
            }),
        });
        let ModelAssessmentDomainSnapshot::Available { entries, .. } = &current.snapshot.models
        else {
            panic!("expected an available slice");
        };
        assert!(matches!(
            &entries[0].state,
            ModelAssessmentEntryState::Assessed {
                profiles,
                ..
            } if matches!(profiles.as_slice(), [ModelAssessment::Unsupported { .. }])
        ));
    }

    #[test]
    fn stale_assessment_task_cannot_remove_its_replacement() {
        let key = AssessmentWorkKey("generation".to_owned());
        let mut active = ActiveAssessments::new();
        let first = active.admit(key.clone()).expect("first admission");
        active.cancel_unreferenced(&std::collections::BTreeSet::new());
        let replacement = active.admit(key.clone()).expect("replacement admission");
        assert_ne!(first, replacement);
        active.finish(&key, first);
        assert!(active.entries.contains_key(&key));
        active.finish(&key, replacement);
        assert!(!active.entries.contains_key(&key));
    }

    #[test]
    fn dropped_target_does_not_request_source_retry() {
        let subject = assessment_subject("pool-resolution");
        let key = AssessmentWorkKey("unresolved".to_owned());
        let mut current = assessment_pool_current();
        assert!(current.replace_models(
            1,
            &[AssessmentTarget {
                entry: ModelAssessmentEntry {
                    subject: subject.clone(),
                    state: ModelAssessmentEntryState::Dropped,
                },
                key: key.clone(),
                work: None,
                drafter_withheld_reason: None,
                context_choice: ContextChoice::Auto,
            }],
        ));
        assert!(!current.read_failed);
        assert!(current.references_dropped(&subject, &key));
        assert!(!current.replace_models(
            1,
            &[AssessmentTarget {
                entry: ModelAssessmentEntry {
                    subject,
                    state: ModelAssessmentEntryState::Assessing,
                },
                key,
                work: None,
                drafter_withheld_reason: None,
                context_choice: ContextChoice::Auto,
            }],
        ));
    }

    #[tokio::test]
    async fn replacing_refinish_task_aborts_the_prior_in_flight_refinish() {
        let mut active = ActiveAssessments::new();
        let (first_started_tx, first_started_rx) = tokio::sync::oneshot::channel();
        let (first_dropped_tx, first_dropped_rx) = tokio::sync::oneshot::channel();
        struct DropSignal(Option<tokio::sync::oneshot::Sender<()>>);
        impl Drop for DropSignal {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }
        let first = magnitude_service_utils::owner::spawn("first refinish", async move {
            let _guard = DropSignal(Some(first_dropped_tx));
            let _ = first_started_tx.send(());
            std::future::pending::<()>().await;
        });
        active.replace_refinish(first);
        first_started_rx.await.expect("first refinish started");

        let (second_done_tx, second_done_rx) = tokio::sync::oneshot::channel();
        let second = magnitude_service_utils::owner::spawn("second refinish", async move {
            let _ = second_done_tx.send(());
        });
        active.replace_refinish(second);

        first_dropped_rx
            .await
            .expect("prior refinish task was aborted and dropped");
        second_done_rx
            .await
            .expect("replacement refinish task completed");
    }

    /// Cold multi-bundle assessment with both plain and drafted catalog models:
    /// - A drafted model whose drafter fit arrives before measurement transitions
    ///   `Assessing -> Pending -> refinish -> Estimated` alongside plain models.
    /// - A drafted model still awaiting its drafter fit when measurement finishes is assessed
    ///   directly in the measured environment once its drafter fit arrives, reaching `Estimated`
    ///   with zero stuck `Assessing` or `Pending` entries.
    #[test]
    fn drafted_models_transition_pending_and_late_drafter_fit_to_estimated() {
        use magnitude_service_contracts::models::{
            ModelPerformance, ModelResidency, PerformanceEvidence,
        };
        let plain = assessment_subject("plain");
        let drafted_early = assessment_subject("drafted-early");
        let drafted_late = assessment_subject("drafted-late");
        let mut current = assessment_pool_current();

        // Initial read: plain starts assessing immediately; both drafted models await their
        // drafter fit (`work: None`).
        current.replace_models(
            1,
            &[
                assessment_target(plain.clone(), "plain-pending"),
                assessment_target(drafted_early.clone(), "awaiting-early"),
                assessment_target(drafted_late.clone(), "awaiting-late"),
            ],
        );
        current.apply_outcome(&AssessmentOutcome {
            key: AssessmentWorkKey("plain-pending".to_owned()),
            result: Ok(fits(&plain, ModelPerformance::Pending)),
        });

        // Early drafted model's drafter fit resolves before measurement completes -> assessed to
        // `Pending`.
        current.replace_models(
            2,
            &[
                assessment_target(plain.clone(), "plain-pending"),
                assessment_target(drafted_early.clone(), "drafted-early-pending"),
                assessment_target(drafted_late.clone(), "awaiting-late"),
            ],
        );
        current.apply_outcome(&AssessmentOutcome {
            key: AssessmentWorkKey("drafted-early-pending".to_owned()),
            result: Ok(fits(&drafted_early, ModelPerformance::Pending)),
        });
        assert_eq!(current.assessed_keys().len(), 2);

        // Measurement completes: both already-assessed models (plain + early drafted) refinish
        // atomically to `Estimated`, while late drafted remains awaiting its fit.
        let estimated = ModelPerformance::Estimated {
            samples: vec![PerformanceEvidence {
                context_tokens: 8_192,
                estimated_tokens_per_second: 42.0,
            }],
        };
        let key = |s: &str| AssessmentWorkKey(s.to_owned());
        let rekeyed = [
            (key("plain-pending"), key("plain-measured")),
            (key("drafted-early-pending"), key("drafted-early-measured")),
        ]
        .into_iter()
        .collect();
        let outcomes = vec![
            AssessmentOutcome {
                key: key("plain-measured"),
                result: Ok(fits(&plain, estimated.clone())),
            },
            AssessmentOutcome {
                key: key("drafted-early-measured"),
                result: Ok(fits(&drafted_early, estimated.clone())),
            },
        ];
        let measured_env = AssessmentEnvironmentId("measured-environment".to_owned());
        current.republish(&measured_env, MeasurementState::Measured, &rekeyed, &outcomes);

        // Late drafted model's drafter fit now resolves under the measured environment.
        current.replace_models(
            3,
            &[
                assessment_target(plain.clone(), "plain-measured"),
                assessment_target(drafted_early.clone(), "drafted-early-measured"),
                assessment_target(drafted_late.clone(), "drafted-late-measured"),
            ],
        );
        assert!(current.references_assessing(&key("drafted-late-measured")));
        current.apply_outcome(&AssessmentOutcome {
            key: key("drafted-late-measured"),
            result: Ok(fits(&drafted_late, estimated.clone())),
        });

        assert!(current.settled(), "all plain and drafted models settled");
        let ModelAssessmentDomainSnapshot::Available { entries, .. } = &current.snapshot.models
        else {
            panic!("models slice must be available");
        };
        assert_eq!(entries.len(), 3);
        for entry in entries {
            assert!(
                matches!(
                    &entry.state,
                    ModelAssessmentEntryState::Assessed { profiles, .. }
                        if matches!(profiles.as_slice(), [ModelAssessment::Fits {
                            residency: ModelResidency::Resident { performance },
                            ..
                        }] if *performance == estimated)
                ),
                "expected Estimated for {:?}, got {:?}",
                entry.subject,
                entry.state
            );
        }
    }

    /// Issues #507 & #694: background assessment concurrency derives from `service_split` so
    /// concurrent assessments plus `seismic-pool` helpers never exceed `(quota / 3).clamp(1, 4)`.
    #[test]
    fn background_assessment_concurrency_is_bounded_to_prevent_cpu_saturation() {
        assert_eq!(background_assessment_concurrency_for(1), 1);
        assert_eq!(background_assessment_concurrency_for(2), 1);
        assert_eq!(background_assessment_concurrency_for(4), 1);
        assert_eq!(background_assessment_concurrency_for(6), 1);
        assert_eq!(background_assessment_concurrency_for(8), 1);
        assert_eq!(background_assessment_concurrency_for(9), 2);
        assert_eq!(background_assessment_concurrency_for(12), 2);
        assert_eq!(background_assessment_concurrency_for(16), 2);
        assert_eq!(background_assessment_concurrency_for(64), 2);
        assert!(
            background_assessment_concurrency() <= 2,
            "background assessment concurrency ({}) must be <= 2 so assessments + seismic-pool stay within background budget",
            background_assessment_concurrency()
        );
    }

    #[test]
    fn model_candidates_retains_not_installed_explore_model_and_excludes_unavailable_and_hidden() {
        use magnitude_service_contracts::models::{
            ExploreQuant, HuggingFaceArtifactSelector, HuggingFaceRepositoryId, LabId,
            LocalModelOrigin, ModelDeveloper, ModelFailure, ModelInstallationOwnership,
            ModelMetadata, ModelParameterization, ModelReleaseDate, ReadyModel,
            ResolvedModelInstallation,
        };

        let make_ready_model = |context_length: u32| ReadyModel {
            metadata: ModelMetadata {
                format: "gguf".to_owned(),
                architecture: "llama".to_owned(),
                quantization: "q4_k_m".to_owned(),
                quantization_name: "Q4_K_M".to_owned(),
                storage_bytes: 1_000,
                maximum_context_length: Some(context_length),
            },
            profile: ServingProfile { context_length },
            speculative_method: None,
        };
        let make_explore = |id: &ModelId, context_length: u32| ExploreModel {
            id: id.clone(),
            group_id: "test-group".to_owned(),
            display_name: "Test Model".to_owned(),
            variant_label: "Q4".to_owned(),
            description: String::new(),
            release_date: ModelReleaseDate::new("2026-01-01").expect("release date"),
            license: "apache-2.0".to_owned(),
            source_urls: Vec::new(),
            parameterization: ModelParameterization::Dense {
                total_parameters: 1,
            },
            developer: ModelDeveloper {
                lab: LabId("test".to_owned()),
                name: "Test".to_owned(),
                country: "US".to_owned(),
            },
            intelligence: 1,
            quant: ExploreQuant {
                repository: HuggingFaceRepositoryId::new("test/model-GGUF".to_owned())
                    .expect("repo"),
                path: HuggingFaceArtifactSelector::new("model-Q4_K_M.gguf".to_owned())
                    .expect("path"),
                revision: "rev1".to_owned(),
                name: "Q4_K_M".to_owned(),
                projector: None,
                download_bytes: 1_000,
            },
            quantization_aware: false,
            desired: make_ready_model(context_length),
            drafter: None,
            legacy_aliases: Vec::new(),
        };
        let make_local = |id: &ModelId, state: LocalModelState| LocalModel {
            model_id: id.clone(),
            origin: LocalModelOrigin::Added {
                repository: HuggingFaceRepositoryId::new("test/model-GGUF".to_owned())
                    .expect("repo"),
                commit: "rev1".to_owned(),
            },
            display_name: "Test Model".to_owned(),
            variant_label: None,
            variant_of: None,
            developer: None,
            files: Vec::new(),
            size_bytes: 0,
            projector: None,
            drafter: None,
            drafter_pending: false,
            drafter_withheld: false,
            drafter_withheld_reason: None,
            recommended_drafter: None,
            license: None,
            profile: ServingProfile {
                context_length: 8_192,
            },
            context_choice: ContextChoice::Auto,
            state,
            update_commit: None,
            legacy_aliases: Vec::new(),
        };
        let installation = ResolvedModelInstallation::Resolved {
            installed_bytes: 1_000,
            primary_path: PathBuf::from("/test/model.gguf"),
            ownership: ModelInstallationOwnership::Magnitude,
        };

        let downloading_id: ModelId = "hf:test/downloading/model-q4.gguf".parse().unwrap();
        let ready_id: ModelId = "hf:test/ready/model-q4.gguf".parse().unwrap();
        let unavailable_id: ModelId = "hf:test/unavailable/model-q4.gguf".parse().unwrap();
        let hidden_id: ModelId = "hf:test/hidden/model-q4.gguf".parse().unwrap();
        let custom_not_installed_id: ModelId =
            "hf:test/custom-only/model-q4.gguf".parse().unwrap();

        let candidates = model_candidates(
            vec![
                make_local(&downloading_id, LocalModelState::NotInstalled),
                make_local(
                    &ready_id,
                    LocalModelState::Ready {
                        installation: installation.clone(),
                        model: make_ready_model(16_384),
                    },
                ),
                make_local(
                    &unavailable_id,
                    LocalModelState::Unavailable {
                        installation,
                        failure: ModelFailure {
                            code: "unreadable".to_owned(),
                            message: "unreadable".to_owned(),
                            retryable: false,
                        },
                    },
                ),
                make_local(&custom_not_installed_id, LocalModelState::NotInstalled),
            ],
            vec![make_local(&hidden_id, LocalModelState::NotInstalled)],
            vec![
                make_explore(&downloading_id, 32_768),
                make_explore(&ready_id, 65_536),
                make_explore(&unavailable_id, 32_768),
                make_explore(&hidden_id, 32_768),
            ],
        );

        assert_eq!(
            candidates,
            vec![
                (
                    ModelAssessmentSubject {
                        model_id: ready_id,
                    },
                    ServingProfile {
                        context_length: 16_384,
                    },
                ),
                (
                    ModelAssessmentSubject {
                        model_id: downloading_id,
                    },
                    ServingProfile {
                        context_length: 32_768,
                    },
                ),
            ]
        );
    }
}
