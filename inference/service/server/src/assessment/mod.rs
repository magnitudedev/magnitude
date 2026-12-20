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
    LocalModel, LocalModelState, LocalModels, MeasurementState, ModelAssessmentDomainSnapshot,
    ModelAssessmentEntry, ModelAssessmentEntryState, ModelAssessmentSubject, ModelAssessments,
    ModelAssessmentsInvalidation, ModelAssessmentsSnapshot, ModelFailure as DomainModelFailure,
    ModelId, ModelServingConfiguration, ServingProfile, VisionChoice,
};
use magnitude_service_models::{CachedModelAssessment, servable_model_bundle_key_for_bundle};

use assessor::{
    AssessmentAdmission, AssessmentOutcome, AssessmentWork, AssessmentWorkKey, BackgroundPriority,
    ModelAssessor, inventory_model_failure,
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

/// Top global catalog ladders (by descending intelligence) promoted into
/// [`BackgroundPriority::CatalogFrontier`].
pub(crate) const FRONTIER_GLOBAL_LADDERS: usize = 6;
/// Top US-developer catalog ladders (by descending intelligence) promoted into
/// [`BackgroundPriority::CatalogFrontier`] so toggling US-only Picks is also fast.
pub(crate) const FRONTIER_US_LADDERS: usize = 3;

/// Priority and ordering metadata for one catalog/local assessment target, shared across
/// initial scheduling, bounded queue draining, and incremental post-measurement refinish.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CatalogScheduleKey {
    pub(crate) priority: BackgroundPriority,
    pub(crate) order_rank: usize,
    pub(crate) batch_group: String,
}

impl Default for CatalogScheduleKey {
    fn default() -> Self {
        Self {
            priority: BackgroundPriority::BackgroundCatalog,
            order_rank: usize::MAX,
            batch_group: String::new(),
        }
    }
}

/// Order catalog items by descending `intelligence` (ECI), promoting the top
/// [`FRONTIER_GLOBAL_LADDERS`] global ladders and top [`FRONTIER_US_LADDERS`] US-developer
/// ladders into [`BackgroundPriority::CatalogFrontier`], and grouping all rungs of each ladder
/// together so each ladder settles completely before moving to the next.
pub(crate) fn prioritize_catalog_items<T>(
    items: Vec<T>,
    meta: impl Fn(&T) -> (&str, u32, &str),
) -> Vec<(T, BackgroundPriority)> {
    let mut ladders: std::collections::HashMap<String, (u32, bool, usize)> =
        std::collections::HashMap::new();
    for (index, item) in items.iter().enumerate() {
        let (group_id, intelligence, country) = meta(item);
        let is_us = country.eq_ignore_ascii_case("US");
        ladders
            .entry(group_id.to_owned())
            .and_modify(|entry| {
                entry.0 = entry.0.max(intelligence);
                entry.1 |= is_us;
            })
            .or_insert((intelligence, is_us, index));
    }

    let mut ranked_ladders: Vec<(String, u32, bool, usize)> = ladders
        .iter()
        .map(|(group_id, &(intelligence, is_us, first_seen))| {
            (group_id.clone(), intelligence, is_us, first_seen)
        })
        .collect();
    ranked_ladders.sort_by_key(|(_, intelligence, _, first_seen)| {
        (std::cmp::Reverse(*intelligence), *first_seen)
    });

    let mut frontier_ladders = std::collections::HashSet::new();
    for (group_id, _, _, _) in ranked_ladders.iter().take(FRONTIER_GLOBAL_LADDERS) {
        frontier_ladders.insert(group_id.clone());
    }
    for (group_id, _, _, _) in ranked_ladders
        .iter()
        .filter(|(_, _, is_us, _)| *is_us)
        .take(FRONTIER_US_LADDERS)
    {
        frontier_ladders.insert(group_id.clone());
    }

    let mut keyed: Vec<(BackgroundPriority, std::cmp::Reverse<u32>, usize, usize, T)> = items
        .into_iter()
        .enumerate()
        .map(|(item_index, item)| {
            let (priority, intelligence, first_seen) = {
                let (group_id, _, _) = meta(&item);
                let &(intelligence, _, first_seen) = ladders
                    .get(group_id)
                    .expect("ladder metadata recorded for every item");
                let priority = if frontier_ladders.contains(group_id) {
                    BackgroundPriority::CatalogFrontier
                } else {
                    BackgroundPriority::BackgroundCatalog
                };
                (priority, intelligence, first_seen)
            };
            (
                priority,
                std::cmp::Reverse(intelligence),
                first_seen,
                item_index,
                item,
            )
        })
        .collect();
    keyed.sort_by_key(|(priority, rev_intel, first_seen, item_index, _)| {
        (*priority, *rev_intel, *first_seen, *item_index)
    });
    keyed
        .into_iter()
        .map(|(priority, _, _, _, item)| (item, priority))
        .collect()
}

struct AssessmentTarget {
    entry: ModelAssessmentEntry,
    key: AssessmentWorkKey,
    work: Option<AssessmentWork>,
    drafter_withheld_reason: Option<DrafterWithheldReason>,
    context_choice: ContextChoice,
    vision_choice: VisionChoice,
    schedule: CatalogScheduleKey,
}

struct CandidateSpec {
    subject: ModelAssessmentSubject,
    profile: ServingProfile,
    schedule: CatalogScheduleKey,
}

#[derive(Clone)]
struct ScheduledWork {
    work: AssessmentWork,
    schedule: CatalogScheduleKey,
}

/// Every model to assess in strict priority order: ready local models first
/// (`LocalModels`), then not-yet-installed Explore models ordered by descending ECI with top
/// global and top-3 US ladders promoted into `CatalogFrontier`.
fn model_candidates(
    local_models: Vec<LocalModel>,
    hidden_models: Vec<LocalModel>,
    explore_models: Vec<ExploreModel>,
) -> Vec<CandidateSpec> {
    let mut seen = std::collections::BTreeSet::new();
    let mut candidates = Vec::new();
    for model in &hidden_models {
        seen.insert(model.model_id.clone());
    }
    for model in local_models {
        match model.state {
            LocalModelState::Ready { model: ready, .. } => {
                seen.insert(model.model_id.clone());
                let order_rank = candidates.len();
                candidates.push(CandidateSpec {
                    subject: ModelAssessmentSubject {
                        model_id: model.model_id,
                    },
                    profile: ready.profile,
                    schedule: CatalogScheduleKey {
                        priority: BackgroundPriority::LocalModels,
                        order_rank,
                        batch_group: "__local__".to_owned(),
                    },
                });
            }
            LocalModelState::Unavailable { .. } => {
                seen.insert(model.model_id.clone());
            }
            LocalModelState::NotInstalled => {}
        }
    }
    let unseen_explore = explore_models
        .into_iter()
        .filter(|explore| seen.insert(explore.id.clone()))
        .collect::<Vec<_>>();
    for (explore, priority) in prioritize_catalog_items(unseen_explore, |explore| {
        (
            explore.group_id.as_str(),
            explore.intelligence,
            explore.developer.country.as_str(),
        )
    }) {
        let order_rank = candidates.len();
        candidates.push(CandidateSpec {
            subject: ModelAssessmentSubject {
                model_id: explore.id,
            },
            profile: explore.desired.profile,
            schedule: CatalogScheduleKey {
                priority,
                order_rank,
                batch_group: explore.group_id,
            },
        });
    }
    candidates
}

struct AssessmentPoolCurrent {
    snapshot: ModelAssessmentsSnapshot,
    entry_keys: std::collections::BTreeMap<ModelAssessmentSubject, AssessmentWorkKey>,
    entry_withheld:
        std::collections::BTreeMap<ModelAssessmentSubject, Option<DrafterWithheldReason>>,
    entry_context_choices: std::collections::BTreeMap<ModelAssessmentSubject, ContextChoice>,
    entry_schedules: std::collections::BTreeMap<ModelAssessmentSubject, CatalogScheduleKey>,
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
    fn serving_state(
        &self,
        model_id: &ModelId,
        configuration: &ModelServingConfiguration,
    ) -> Option<&ModelAssessmentEntryState> {
        let entry = assessment_domain_entries(&self.snapshot.models)
            .iter()
            .find(|entry| entry.subject.model_id() == model_id)?;
        if self.revalidating.contains(&entry.subject) {
            return None;
        }
        let work = self
            .entry_keys
            .get(&entry.subject)
            .and_then(|key| self.works.get(key));
        match work {
            Some(work) => {
                // Configuration changes are visible before the pool reconciles its entries.
                // The bundle key includes the draft package, even for changes within one method.
                (servable_model_bundle_key_for_bundle(&work.configuration.bundle)
                    == servable_model_bundle_key_for_bundle(&configuration.bundle))
                    .then_some(&entry.state)
            }
            None if matches!(entry.state, ModelAssessmentEntryState::Assessed { .. }) => None,
            None => Some(&entry.state),
        }
    }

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
        let schedules_by_entry = targets
            .iter()
            .map(|target| (target.entry.subject.clone(), target.schedule.clone()))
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
                    let mut state = state.clone();
                    let vision_disabled = target.vision_choice.is_disabled()
                        || target
                            .work
                            .as_ref()
                            .is_some_and(|work| !work.configuration.bundle.vision_enabled());
                    if vision_disabled
                        && let ModelAssessmentEntryState::Assessed { capabilities, .. } =
                            &mut state
                    {
                        capabilities.vision = false;
                    }
                    entry.state = state;
                    revalidating.insert(entry.subject.clone());
                }
                entry
            })
            .collect::<Vec<_>>();
        let next = ModelAssessmentDomainSnapshot::Available {
            source_revision,
            entries,
        };
        self.entry_schedules = schedules_by_entry;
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

    fn republish_batch(
        &mut self,
        environment: &AssessmentEnvironmentId,
        measurement: MeasurementState,
        rekeyed: &std::collections::BTreeMap<AssessmentWorkKey, AssessmentWorkKey>,
        outcomes: &[AssessmentOutcome],
        finalize_environment: bool,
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
                    self.revalidating.remove(&entry.subject);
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
        if finalize_environment {
            self.snapshot.environment_id = environment.clone();
        }
        self.snapshot.measurement = measurement;
        applied
    }

    #[cfg(test)]
    fn republish(
        &mut self,
        environment: &AssessmentEnvironmentId,
        measurement: MeasurementState,
        rekeyed: &std::collections::BTreeMap<AssessmentWorkKey, AssessmentWorkKey>,
        outcomes: &[AssessmentOutcome],
    ) -> AppliedAssessmentOutcome {
        self.republish_batch(environment, measurement, rekeyed, outcomes, true)
    }

    fn set_models_pending(&mut self, source_revision: u64) -> bool {
        let next = ModelAssessmentDomainSnapshot::Pending { source_revision };
        if self.snapshot.models == next {
            return false;
        }
        self.entry_keys.clear();
        self.entry_withheld.clear();
        self.entry_context_choices.clear();
        self.entry_schedules.clear();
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

    /// Whether cached model preparations and release planner headers can be released without
    /// forcing an imminent post-measurement `refinish` to re-prepare every model from scratch.
    fn can_release_caches(&self, active_environment_id: &AssessmentEnvironmentId) -> bool {
        self.settled()
            && matches!(
                self.snapshot.measurement,
                MeasurementState::Measured | MeasurementState::Failed { .. }
            )
            && self.snapshot.environment_id == *active_environment_id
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

/// Hydrates disk-cached enrichment decisions (`Reach::Local` drafter fit and Explore drafter
/// withholding) into the in-memory enrichment map before [`ManagedModelAssessments`] builds its
/// snapshot, preventing `Assessing` bounces on warm restarts.
pub trait LocalEnrichmentHydrator: Send + Sync + 'static {
    fn hydrate_cached_enrichment<'a>(
        &'a self,
        environment: &'a Arc<AssessmentEnvironment>,
        local_model_ids: &'a [ModelId],
        explore_model_ids: &'a [ModelId],
    ) -> BoxFuture<'a, bool>;
}

pub struct ManagedModelAssessments {
    assessor: Arc<ModelAssessor>,
    explore: Arc<dyn ExploreCatalog>,
    local: Arc<dyn LocalModels>,
    enrichment_hydrator: Option<Arc<dyn LocalEnrichmentHydrator>>,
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

    /// A share of the device for one attempt, where it is the host's cores: waits for any
    /// measurement job or interactive `Prepare` tuning hold, and for background attempts (proven
    /// via an already-acquired [`BackgroundPermit`](assessor::BackgroundPermit)) also yields while
    /// residency is loading or actively serving (resuming once vacant or genuinely idle).
    pub(crate) async fn share(&self, admission: AssessmentAdmission<'_>) -> Option<DeviceShare> {
        match &self.device {
            Some(device) => Some(match admission {
                AssessmentAdmission::Interactive => device.share_after_measurement().await,
                AssessmentAdmission::Background(_) => device.share_for_background_host().await,
            }),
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
    /// Bounded priority queue stored in reverse priority order so `pop()` yields the highest
    /// priority (lowest `(priority, order_rank)`) item in O(1).
    pending: Vec<ScheduledWork>,
    refinish_task: Option<magnitude_service_utils::owner::Owner>,
}

impl ActiveAssessments {
    fn new() -> Self {
        Self {
            next_id: 1,
            entries: std::collections::BTreeMap::new(),
            pending: Vec::new(),
            refinish_task: None,
        }
    }

    fn replace_refinish(&mut self, task: magnitude_service_utils::owner::Owner) {
        if let Some(previous) = self.refinish_task.replace(task) {
            previous.abort();
        }
    }

    fn enqueue(
        &mut self,
        items: Vec<ScheduledWork>,
        assessing: &std::collections::HashSet<AssessmentWorkKey>,
    ) {
        let mut by_key: std::collections::BTreeMap<AssessmentWorkKey, ScheduledWork> =
            std::mem::take(&mut self.pending)
                .into_iter()
                .filter(|item| {
                    assessing.contains(&item.work.key) && !self.entries.contains_key(&item.work.key)
                })
                .map(|item| (item.work.key.clone(), item))
                .collect();
        for item in items {
            if assessing.contains(&item.work.key) && !self.entries.contains_key(&item.work.key) {
                by_key.insert(item.work.key.clone(), item);
            }
        }
        let mut next: Vec<ScheduledWork> = by_key.into_values().collect();
        next.sort_by_key(|item| {
            (
                std::cmp::Reverse(item.schedule.priority),
                std::cmp::Reverse(item.schedule.order_rank),
            )
        });
        self.pending = next;
    }

    fn pop_next(
        &mut self,
        assessing: &std::collections::HashSet<AssessmentWorkKey>,
    ) -> Option<(ScheduledWork, u64)> {
        while let Some(item) = self.pending.pop() {
            if !assessing.contains(&item.work.key) {
                continue;
            }
            if let Some(id) = self.admit(item.work.key.clone()) {
                return Some((item, id));
            }
        }
        None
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
        self.pending
            .retain(|item| referenced.contains(&item.work.key));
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
        Self::start_with_hydrator(assessor, explore, local, measurement, host, None)
    }

    pub fn start_with_hydrator(
        assessor: Arc<ModelAssessor>,
        explore: Arc<dyn ExploreCatalog>,
        local: Arc<dyn LocalModels>,
        measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
        host: HostDevice,
        enrichment_hydrator: Option<Arc<dyn LocalEnrichmentHydrator>>,
    ) -> Arc<Self> {
        let (changes, _) = tokio::sync::watch::channel(0);
        let environment_id = assessor.environment().id.clone();
        let state = measurement.borrow().state.clone();
        let service = Arc::new(Self {
            assessor,
            explore,
            local,
            enrichment_hydrator,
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
                entry_schedules: std::collections::BTreeMap::new(),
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
        let active_environment_id = self.assessor.environment().id.clone();
        let mut current = self
            .current
            .write()
            .expect("assessment state lock poisoned");
        let was_releasable = current.can_release_caches(&active_environment_id);
        if !mutate(&mut current) {
            return false;
        }
        current.snapshot.revision = current.snapshot.revision.saturating_add(1);
        let revision = current.snapshot.revision;
        let now_releasable = current.can_release_caches(&active_environment_id);
        self.host.observe(&current);
        drop(current);
        if !was_releasable && now_releasable {
            self.assessor.release_caches();
        }
        self.changes.send_replace(revision);
        true
    }

    fn target_entry(
        &self,
        candidate: CandidateSpec,
        dropped: &std::collections::BTreeMap<ModelAssessmentSubject, AssessmentWorkKey>,
    ) -> AssessmentTarget {
        let CandidateSpec {
            subject,
            profile,
            schedule,
        } = candidate;
        let drafter_withheld_reason = self
            .assessor
            .model_drafter_withheld_reason(subject.model_id());
        let context_choice = self.assessor.model_context_choice(subject.model_id());
        let vision_choice = self.assessor.model_vision_choice(subject.model_id());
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
                vision_choice,
                schedule,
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
                vision_choice,
                schedule,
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
                    vision_choice,
                    schedule,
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
                vision_choice,
                schedule,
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
                    vision_choice,
                    schedule,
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
        if let Some(hydrator) = &self.enrichment_hydrator {
            let environment = self.assessor.environment();
            let pending_local = local
                .models
                .iter()
                .filter(|model| matches!(model.state, LocalModelState::Ready { .. }))
                .filter(|model| {
                    self.assessor.awaits_drafter_fit(&ModelAssessmentSubject {
                        model_id: model.model_id.clone(),
                    })
                })
                .map(|model| model.model_id.clone())
                .collect::<Vec<_>>();
            let pending_explore = explore
                .models
                .iter()
                .filter(|model| {
                    self.assessor
                        .awaits_explore_drafter_fit(&ModelAssessmentSubject {
                            model_id: model.id.clone(),
                        })
                })
                .map(|model| model.id.clone())
                .collect::<Vec<_>>();
            if !pending_local.is_empty() || !pending_explore.is_empty() {
                hydrator
                    .hydrate_cached_enrichment(&environment, &pending_local, &pending_explore)
                    .await;
            }
        }
        let (dropped, retained) = {
            let current = self
                .current
                .read()
                .expect("assessment state lock poisoned");
            (current.dropped_keys(), current.retained_terminal_states())
        };
        let mut targets = model_candidates(local.models, local.hidden, explore.models)
            .into_iter()
            .map(|candidate| self.target_entry(candidate, &dropped))
            .collect::<Vec<_>>();
        let cache_lookups = targets
            .iter()
            .enumerate()
            .filter_map(|(index, target)| {
                if !matches!(target.entry.state, ModelAssessmentEntryState::Assessing) {
                    return None;
                }
                if retained.contains_key(&(target.key.clone(), target.drafter_withheld_reason)) {
                    return None;
                }
                let work = target.work.as_ref()?;
                Some((index, work.key.0.clone()))
            })
            .collect::<Vec<_>>();
        if !cache_lookups.is_empty() {
            let models = Arc::clone(self.assessor.models());
            let hydrated = magnitude_service_utils::blocking::run(move || {
                cache_lookups
                    .into_iter()
                    .filter_map(|(index, evidence)| {
                        let cached = models.read_model_assessment(&evidence)?;
                        Some((index, cached))
                    })
                    .collect::<Vec<_>>()
            })
            .await;
            for (index, cached) in hydrated {
                let target = &mut targets[index];
                target.entry.state = assessed_state(
                    &cached,
                    target.drafter_withheld_reason,
                    target.context_choice,
                );
            }
        }
        let work = targets
            .iter()
            .filter(|target| matches!(target.entry.state, ModelAssessmentEntryState::Assessing))
            .filter_map(|target| {
                Some(ScheduledWork {
                    work: target.work.clone()?,
                    schedule: target.schedule.clone(),
                })
            })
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

    fn schedule(self: &Arc<Self>, work: Vec<ScheduledWork>) {
        if work.is_empty() {
            self.drain_queue();
            return;
        }
        let assessing = self
            .current
            .read()
            .expect("assessment state lock poisoned")
            .assessing_keys();
        {
            let mut active = self.active.lock().expect("assessment owner lock poisoned");
            active.enqueue(work, &assessing);
        }
        self.drain_queue();
    }

    /// Admit up to `background_concurrency` highest-priority queued assessments instead of
    /// spawning all 73 catalog tasks upfront.
    fn drain_queue(self: &Arc<Self>) {
        let concurrency = self.assessor.background_concurrency();
        let assessing = self
            .current
            .read()
            .expect("assessment state lock poisoned")
            .assessing_keys();
        let mut to_spawn = Vec::new();
        {
            let mut active = self.active.lock().expect("assessment owner lock poisoned");
            while active.entries.len() < concurrency {
                let Some((item, active_id)) = active.pop_next(&assessing) else {
                    break;
                };
                to_spawn.push((item, active_id));
            }
        }
        for (item, active_id) in to_spawn {
            let service = Arc::clone(self);
            let task_key = item.work.key.clone();
            let runner_key = task_key.clone();
            let priority = item.schedule.priority;
            let abort = magnitude_service_utils::owner::spawn("an assessment attempt", async move {
                if let Some(outcome) = service.attempt(item.work, priority).await {
                    service.publish_outcome(outcome);
                }
                {
                    let mut active = service
                        .active
                        .lock()
                        .expect("assessment owner lock poisoned");
                    active.finish(&runner_key, active_id);
                }
                service.drain_queue();
            });
            let mut active = self.active.lock().expect("assessment owner lock poisoned");
            if let Err(abort) = active.attach(&task_key, active_id, abort) {
                abort.abort();
            }
        }
    }

    /// One attempt at `item` within the shared background concurrency cap and the target
    /// deadline, sharing the host's device where it is measured; `None` when the pool is closing.
    async fn attempt(
        &self,
        item: AssessmentWork,
        priority: BackgroundPriority,
    ) -> Option<AssessmentOutcome> {
        let permit = self.assessor.acquire_background_permit(priority).await;
        self.run_attempt(item, AssessmentAdmission::Background(&permit))
            .await
    }

    /// Execute one assessment attempt (after admission / concurrency control), sharing the host's
    /// device where it is measured.
    async fn run_attempt(
        &self,
        item: AssessmentWork,
        admission: AssessmentAdmission<'_>,
    ) -> Option<AssessmentOutcome> {
        let _share = self.host.share(admission).await;
        let key = item.key.clone();
        Some(
            tokio::time::timeout(
                MODEL_ASSESSMENT_TIMEOUT,
                self.assessor.assess_with_admission(item, admission),
            )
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
        let (unassessed, refinished) = {
            let mut current = self
                .current
                .write()
                .expect("assessment state lock poisoned");
            let schedule_by_key: std::collections::BTreeMap<AssessmentWorkKey, CatalogScheduleKey> =
                current
                    .entry_keys
                    .iter()
                    .filter_map(|(subject, key)| {
                        let schedule = current.entry_schedules.get(subject)?.clone();
                        Some((key.clone(), schedule))
                    })
                    .collect();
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
            let mut unassessed = Vec::new();
            let mut refinished = Vec::new();
            for (old_key, work) in rekeyed {
                let schedule = schedule_by_key
                    .get(&old_key)
                    .cloned()
                    .unwrap_or_default();
                if assessed.contains(&old_key) {
                    refinished.push((old_key, work, schedule));
                } else {
                    unassessed.push(ScheduledWork { work, schedule });
                }
            }
            (unassessed, refinished)
        };
        self.cancel_unreferenced();
        self.refinish(environment, refinished, measurement);
        self.schedule(unassessed);
    }

    /// Finish each assessed model's work in `environment` again in descending-ECI / frontier-first
    /// order, publishing each ladder batch incrementally without passing entries back through
    /// `Assessing`. `snapshot.environment_id` advances only on the final batch so consumers
    /// checking `environment_id` never observe un-refinished entries under the new environment ID.
    fn refinish(
        self: &Arc<Self>,
        environment: Arc<AssessmentEnvironment>,
        refinished: Vec<(AssessmentWorkKey, AssessmentWork, CatalogScheduleKey)>,
        measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
    ) {
        let service = Arc::clone(self);
        let batches = group_refinish_batches(refinished);
        let handle = magnitude_service_utils::owner::spawn("an assessment refinish", async move {
            if batches.is_empty() {
                let mut current = service
                    .current
                    .write()
                    .expect("assessment state lock poisoned");
                if service.assessor.environment().id != environment.id {
                    return;
                }
                let state = measurement.borrow().state.clone();
                current.republish_batch(
                    &environment.id,
                    state,
                    &std::collections::BTreeMap::new(),
                    &[],
                    true,
                );
                current.snapshot.revision = current.snapshot.revision.saturating_add(1);
                let revision = current.snapshot.revision;
                let now_releasable = current.can_release_caches(&environment.id);
                service.host.observe(&current);
                drop(current);
                if now_releasable {
                    service.assessor.release_caches();
                }
                service.changes.send_replace(revision);
                return;
            }
            // Share the assessor's bounded background permit pool with unassessed preparations
            // and Explore drafter fits so environment adoption never fans out across >cap tasks.
            let concurrency = service.assessor.background_concurrency();
            let total_batches = batches.len();
            for (batch_index, batch) in batches.into_iter().enumerate() {
                if service.assessor.environment().id != environment.id {
                    return;
                }
                let is_final = batch_index + 1 == total_batches;
                let batch_items: Vec<(AssessmentWork, BackgroundPriority)> = batch
                    .iter()
                    .map(|(_, work, schedule)| (work.clone(), schedule.priority))
                    .collect();
                let outcomes = futures_util::stream::iter(batch_items)
                .map(|(work, priority)| {
                    let service = Arc::clone(&service);
                    async move { service.attempt(work, priority).await }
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
                let keys = batch
                    .iter()
                    .map(|(old, work, _)| (old.clone(), work.key.clone()))
                    .collect();
                current
                    .works
                    .extend(batch.into_iter().map(|(_, work, _)| (work.key.clone(), work)));
                let state = measurement.borrow().state.clone();
                let applied = current.republish_batch(
                    &environment.id,
                    state,
                    &keys,
                    &outcomes,
                    is_final,
                );
                current.snapshot.revision = current.snapshot.revision.saturating_add(1);
                let revision = current.snapshot.revision;
                let now_releasable = current.can_release_caches(&environment.id);
                service.host.observe(&current);
                drop(current);
                if is_final && now_releasable {
                    service.assessor.release_caches();
                }
                log_dropped_models(applied.dropped_models);
                service.changes.send_replace(revision);
            }
        });
        self.active
            .lock()
            .expect("assessment owner lock poisoned")
            .replace_refinish(handle);
    }

    fn publish_outcome(&self, outcome: AssessmentOutcome) {
        let active_environment_id = self.assessor.environment().id.clone();
        let mut current = self
            .current
            .write()
            .expect("assessment state lock poisoned");
        let was_releasable = current.can_release_caches(&active_environment_id);
        let applied = current.apply_outcome(&outcome);
        if !applied.changed {
            return;
        }
        current.snapshot.revision = current.snapshot.revision.saturating_add(1);
        let revision = current.snapshot.revision;
        let now_releasable = current.can_release_caches(&active_environment_id);
        self.host.observe(&current);
        drop(current);
        if !was_releasable && now_releasable {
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

    /// Read the verdict and its work identity together. A retained display verdict is never
    /// returned as current serving evidence.
    pub(crate) fn serving_state(
        &self,
        model_id: &ModelId,
        configuration: &ModelServingConfiguration,
    ) -> Result<Option<ModelAssessmentEntryState>, InventoryError> {
        let current = self
            .current
            .read()
            .map_err(|_| InventoryError::Internal("assessment state lock poisoned".to_owned()))?;
        Ok(current.serving_state(model_id, configuration).cloned())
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

fn group_refinish_batches(
    mut items: Vec<(AssessmentWorkKey, AssessmentWork, CatalogScheduleKey)>,
) -> Vec<Vec<(AssessmentWorkKey, AssessmentWork, CatalogScheduleKey)>> {
    items.sort_by_key(|(_, _, schedule)| (schedule.priority, schedule.order_rank));
    let mut batches: Vec<Vec<(AssessmentWorkKey, AssessmentWork, CatalogScheduleKey)>> = Vec::new();
    for item in items {
        let same_group = batches
            .last()
            .and_then(|batch| batch.first())
            .is_some_and(|first| {
                first.2.priority == item.2.priority && first.2.batch_group == item.2.batch_group
            });
        if same_group {
            batches.last_mut().expect("batch exists").push(item);
        } else {
            batches.push(vec![item]);
        }
    }
    batches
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
#[cfg(test)]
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
        ModelAssessment, ModelPackage, ModelPackageId, ModelServingConfiguration, ServableModelBundle,
    };
    use std::path::PathBuf;

    fn test_package(model_id: &str) -> ModelPackage {
        ModelPackage {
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
        }
    }

    fn test_configuration(model_id: &str) -> ModelServingConfiguration {
        ModelServingConfiguration {
            bundle: ServableModelBundle::Standalone {
                package: test_package(model_id),
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            },
            profile: magnitude_service_contracts::models::ServingProfile {
                context_length: 8_192,
            },
            image_tokens: None,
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
            vision_choice: VisionChoice::Auto,
            schedule: CatalogScheduleKey::default(),
        }
    }

    /// Where the measured device is the host's cores, an attempt's share keeps a job from taking
    /// it, and waits for one that holds it to end without preempting it; where it is not, an
    /// attempt shares nothing.
    #[tokio::test(start_paused = true)]
    async fn attempts_share_the_host_cores_with_the_measurement_job() {
        let device = DeviceLock::default();
        let scheduler = assessor::AssessmentScheduler::new(1, 1);
        let permit = scheduler
            .acquire_background(BackgroundPriority::BackgroundCatalog)
            .await;
        let share = HostDevice::new(&device, true)
            .share(AssessmentAdmission::Background(&permit))
            .await;
        assert!(share.is_some());
        assert!(device.try_job().is_none());
        drop(share);
        let mut job = device.try_job().unwrap();
        let host = HostDevice::new(&device, true);
        let wait_scheduler = Arc::clone(&scheduler);
        let waiting = tokio::spawn(async move {
            let permit = wait_scheduler
                .acquire_background(BackgroundPriority::BackgroundCatalog)
                .await;
            host.share(AssessmentAdmission::Background(&permit))
                .await
                .is_some()
        });
        tokio::select! {
            () = job.preempted() => panic!("an attempt preempted the job"),
            () = tokio::time::sleep(std::time::Duration::from_secs(60)) => {}
        }
        assert!(!waiting.is_finished());
        drop(permit);
        drop(job);
        assert!(waiting.await.unwrap());
        let permit2 = scheduler
            .acquire_background(BackgroundPriority::BackgroundCatalog)
            .await;
        assert!(
            HostDevice::new(&device, false)
                .share(AssessmentAdmission::Background(&permit2))
                .await
                .is_none()
        );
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
            entry_schedules: std::collections::BTreeMap::new(),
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
    fn served_profile_ignores_previous_bundle_before_and_during_revalidation() {
        use magnitude_service_contracts::models::{
            DrafterVerdict, ModelAssessmentId, ModelPerformance, ProjectorVerdict,
            SpeculativeDraftSource, SpeculativeMethod,
        };

        let mut current = assessment_pool_current();
        let subject = assessment_subject("drafter-switch");
        let id = subject.model_id();
        let standalone = test_configuration("target");
        let drafted = |name| ModelServingConfiguration {
            bundle: ServableModelBundle::SpeculativeDecoding {
                target: test_package("target"),
                draft_source: SpeculativeDraftSource::Separate {
                    draft: test_package(name),
                },
                method: SpeculativeMethod::DFlash2,
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            },
            profile: standalone.profile.clone(),
            image_tokens: None,
        };
        let first_drafter = drafted("draft-a");
        let second_drafter = drafted("draft-b");
        let environment = candidates::hub_tests::cpu_environment();
        let target = |configuration: &ModelServingConfiguration| {
            let work = ModelAssessor::work_for(
                &environment,
                configuration.clone(),
                configuration.profile.clone(),
                ContextChoice::Auto,
            );
            AssessmentTarget {
                entry: ModelAssessmentEntry {
                    subject: subject.clone(),
                    state: ModelAssessmentEntryState::Assessing,
                },
                key: work.key.clone(),
                work: Some(work),
                drafter_withheld_reason: None,
                context_choice: ContextChoice::Auto,
                vision_choice: VisionChoice::Auto,
                schedule: CatalogScheduleKey::default(),
            }
        };
        let standalone_target = target(&standalone);
        let drafted_target = target(&first_drafter);
        let first_fit = fits(&subject, ModelPerformance::Pending);
        let mut drafted_refusal = first_fit.clone();
        drafted_refusal.profile = ModelAssessment::DoesNotFit {
            profile: first_drafter.profile.clone(),
            shortfall: first_drafter.profile.clone(),
            assessment_id: ModelAssessmentId("draft-does-not-fit".to_owned()),
            memory: Vec::new(),
            limiting_resource: "memory".to_owned(),
            deficit_bytes: 1,
            projector: ProjectorVerdict::None,
            drafter: DrafterVerdict::Bound {
                method: SpeculativeMethod::DFlash2,
                memory_bytes: 2,
            },
            tight_fit_context: None,
            fits_without_vision: false,
        };

        let standalone_key = standalone_target.key.clone();
        current.replace_models(1, &[standalone_target]);
        current.apply_outcome(&AssessmentOutcome {
            key: standalone_key,
            result: Ok(first_fit),
        });
        assert!(matches!(
            current.serving_state(id, &standalone),
            Some(ModelAssessmentEntryState::Assessed { profiles, .. })
                if matches!(profiles.as_slice(), [ModelAssessment::Fits { .. }])
        ));
        assert!(current.serving_state(id, &first_drafter).is_none());

        let drafted_key = drafted_target.key.clone();
        current.replace_models(2, &[drafted_target]);
        assert!(matches!(
            &assessment_domain_entries(&current.snapshot.models)[0].state,
            ModelAssessmentEntryState::Assessed { .. }
        ));
        assert!(current.serving_state(id, &first_drafter).is_none());
        current.apply_outcome(&AssessmentOutcome {
            key: drafted_key,
            result: Ok(drafted_refusal),
        });
        assert!(matches!(
            current.serving_state(id, &first_drafter),
            Some(ModelAssessmentEntryState::Assessed { profiles, .. })
                if matches!(profiles.as_slice(), [ModelAssessment::DoesNotFit { .. }])
        ));
        assert!(current.serving_state(id, &standalone).is_none());
        assert!(current.serving_state(id, &second_drafter).is_none());
        let second_target = target(&second_drafter);
        let second_key = second_target.key.clone();
        current.replace_models(3, &[second_target]);
        assert!(current.serving_state(id, &second_drafter).is_none());
        current.apply_outcome(&AssessmentOutcome {
            key: second_key,
            result: Err(assessment_failure()),
        });
        assert!(matches!(
            current.serving_state(id, &second_drafter),
            Some(ModelAssessmentEntryState::Dropped)
        ));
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
                vision_choice: VisionChoice::Auto,
                schedule: CatalogScheduleKey::default(),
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
                vision_choice: VisionChoice::Auto,
                schedule: CatalogScheduleKey::default(),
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
            vision_choice: magnitude_service_contracts::models::VisionChoice::Auto,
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

        let candidates: Vec<_> = model_candidates(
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
        )
        .into_iter()
        .map(|spec| (spec.subject, spec.profile, spec.schedule.priority))
        .collect();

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
                    BackgroundPriority::LocalModels,
                ),
                (
                    ModelAssessmentSubject {
                        model_id: downloading_id,
                    },
                    ServingProfile {
                        context_length: 32_768,
                    },
                    BackgroundPriority::CatalogFrontier,
                ),
            ]
        );
        assert!(BackgroundPriority::LocalModels < BackgroundPriority::CatalogFrontier);
    }

    #[test]
    fn prioritize_catalog_items_orders_descending_eci_and_promotes_top_three_us_ladders() {
        // 10 ladders (7 non-US, 4 US) in ascending/mixed order, some with multiple rungs.
        let items = vec![
            ("cn-low", "cn-low-q4", 20u32, "CN"),
            ("us-4", "us-4-q4", 15, "US"),
            ("us-3", "us-3-q4", 21, "US"),
            ("cn-7", "cn-7-q4", 49, "CN"),
            ("us-2", "us-2-q4", 30, "US"),
            ("cn-1", "cn-1-q4", 70, "CN"),
            ("cn-1", "cn-1-q8", 70, "CN"),
            ("fr-2", "fr-2-q4", 68, "FR"),
            ("cn-3", "cn-3-q4", 64, "CN"),
            ("fr-4", "fr-4-q4", 62, "FR"),
            ("cn-5", "cn-5-q4", 60, "CN"),
            ("cn-6", "cn-6-q4", 51, "CN"),
            ("us-1", "us-1-q4", 38, "US"),
            ("us-1", "us-1-q8", 38, "US"),
        ];
        let ordered = prioritize_catalog_items(items, |item| (item.0, item.2, item.3));

        let frontier: Vec<&str> = ordered
            .iter()
            .filter(|(_, p)| *p == BackgroundPriority::CatalogFrontier)
            .map(|(item, _)| item.1)
            .collect();
        let background: Vec<&str> = ordered
            .iter()
            .filter(|(_, p)| *p == BackgroundPriority::BackgroundCatalog)
            .map(|(item, _)| item.1)
            .collect();

        // Top 6 global ladders (70, 68, 64, 62, 60, 51) + top 3 US ladders (38, 30, 21) in descending ECI,
        // with multi-rung ladders grouped together in original rung order.
        assert_eq!(
            frontier,
            vec![
                "cn-1-q4", "cn-1-q8", "fr-2-q4", "cn-3-q4", "fr-4-q4", "cn-5-q4", "cn-6-q4",
                "us-1-q4", "us-1-q8", "us-2-q4", "us-3-q4",
            ]
        );
        // Remaining ladders (49, 20, 15) in descending ECI.
        assert_eq!(background, vec!["cn-7-q4", "cn-low-q4", "us-4-q4"]);
    }

    #[test]
    fn incremental_republish_batch_preserves_unrefined_pending_entries_and_finalizes_environment_last() {
        use magnitude_service_contracts::models::{
            ModelPerformance, ModelResidency, PerformanceEvidence,
        };
        let frontier = assessment_subject("frontier");
        let tail = assessment_subject("tail");
        let mut current = assessment_pool_current();
        current.replace_models(
            1,
            &[
                assessment_target(frontier.clone(), "frontier-pending"),
                assessment_target(tail.clone(), "tail-pending"),
            ],
        );
        current.apply_outcome(&AssessmentOutcome {
            key: AssessmentWorkKey("frontier-pending".to_owned()),
            result: Ok(fits(&frontier, ModelPerformance::Pending)),
        });
        current.apply_outcome(&AssessmentOutcome {
            key: AssessmentWorkKey("tail-pending".to_owned()),
            result: Ok(fits(&tail, ModelPerformance::Pending)),
        });

        let estimated = ModelPerformance::Estimated {
            samples: vec![PerformanceEvidence {
                context_tokens: 8_192,
                estimated_tokens_per_second: 48.0,
            }],
        };
        let pending_env = AssessmentEnvironmentId("test-environment".to_owned());
        let measured_env = AssessmentEnvironmentId("measured-environment".to_owned());

        assert!(
            !current.can_release_caches(&pending_env),
            "settling before measurement finishes must keep preparations warm for refinish"
        );

        // Batch 1 (frontier only, finalize_environment = false):
        let batch1_keys = [(
            AssessmentWorkKey("frontier-pending".to_owned()),
            AssessmentWorkKey("frontier-measured".to_owned()),
        )]
        .into_iter()
        .collect();
        current.republish_batch(
            &measured_env,
            MeasurementState::Measured,
            &batch1_keys,
            &[AssessmentOutcome {
                key: AssessmentWorkKey("frontier-measured".to_owned()),
                result: Ok(fits(&frontier, estimated.clone())),
            }],
            false,
        );

        // Measurement is already Measured, frontier is Estimated, tail is STILL Pending, and
        // environment_id does not flip until the final batch completes.
        assert_eq!(current.snapshot.measurement, MeasurementState::Measured);
        assert_eq!(
            current.snapshot.environment_id,
            AssessmentEnvironmentId("test-environment".to_owned())
        );
        let ModelAssessmentDomainSnapshot::Available { entries, .. } = &current.snapshot.models
        else {
            panic!("models slice must be available");
        };
        assert!(matches!(
            &entries[0].state,
            ModelAssessmentEntryState::Assessed { profiles, .. }
                if matches!(profiles.as_slice(), [ModelAssessment::Fits {
                    residency: ModelResidency::Resident { performance },
                    ..
                }] if *performance == estimated)
        ));
        assert!(matches!(
            &entries[1].state,
            ModelAssessmentEntryState::Assessed { profiles, .. }
                if matches!(profiles.as_slice(), [ModelAssessment::Fits {
                    residency: ModelResidency::Resident { performance: ModelPerformance::Pending },
                    ..
                }])
        ));

        // Batch 2 (tail, finalize_environment = true):
        let batch2_keys = [(
            AssessmentWorkKey("tail-pending".to_owned()),
            AssessmentWorkKey("tail-measured".to_owned()),
        )]
        .into_iter()
        .collect();
        assert!(
            !current.can_release_caches(&measured_env),
            "mid-refinish batches must not wipe preparations before finalization"
        );
        current.republish_batch(
            &measured_env,
            MeasurementState::Measured,
            &batch2_keys,
            &[AssessmentOutcome {
                key: AssessmentWorkKey("tail-measured".to_owned()),
                result: Ok(fits(&tail, estimated.clone())),
            }],
            true,
        );
        assert_eq!(current.snapshot.environment_id, measured_env);
        assert!(
            current.can_release_caches(&measured_env),
            "final refinish batch under Measured unlocks cache release"
        );
        let ModelAssessmentDomainSnapshot::Available { entries, .. } = &current.snapshot.models
        else {
            panic!("models slice must be available");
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
    }

    #[test]
    fn replace_models_clamps_vision_capability_when_vision_choice_flips_to_disabled() {
        use magnitude_service_contracts::models::ModelPerformance;

        let mut current = assessment_pool_current();
        let subject = assessment_subject("vision-clamp");
        let auto_target = assessment_target(subject.clone(), "vision-auto");
        let auto_key = auto_target.key.clone();
        current.replace_models(1, &[auto_target]);

        let mut vision_fit = fits(&subject, ModelPerformance::Pending);
        vision_fit.capabilities.vision = true;
        current.apply_outcome(&AssessmentOutcome {
            key: auto_key,
            result: Ok(vision_fit),
        });

        let ModelAssessmentDomainSnapshot::Available { entries, .. } = &current.snapshot.models
        else {
            panic!("models slice must be available");
        };
        assert!(matches!(
            &entries[0].state,
            ModelAssessmentEntryState::Assessed { capabilities, .. } if capabilities.vision
        ));

        // Flip vision_choice to Disabled with a new assessment work key: while revalidating, the
        // carried-over Assessed state must immediately report capabilities.vision == false.
        let mut disabled_target = assessment_target(subject.clone(), "vision-disabled");
        disabled_target.vision_choice = VisionChoice::Disabled;
        assert!(current.replace_models(2, &[disabled_target]));
        assert!(current.revalidating.contains(&subject));

        let ModelAssessmentDomainSnapshot::Available { entries, .. } = &current.snapshot.models
        else {
            panic!("models slice must be available");
        };
        assert!(matches!(
            &entries[0].state,
            ModelAssessmentEntryState::Assessed { capabilities, .. } if !capabilities.vision
        ));
    }
}
