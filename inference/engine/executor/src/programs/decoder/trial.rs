//! Private replacements execute on their own state and output leases. Only
//! the generation registry may promote their exact, joined executable cohort.

use super::{
    AdmittedSelectionPlan, Arc, CandidateGeneration, CollectivePrecisionPolicy, CompiledPlanKey,
    CompiledRowPlan, DecoderProgram, FamilyId, FormedRegionCompileCache, GenerationError,
    GenerationId, GenerationPin, GraphCompatDigest, HashMap, Instant, PublishReceipt,
    StateBindings, StepLaunchMetadata, StepSource, StepUploadView, TargetReadoutGraphResult,
    TargetReloadError, TokenInput,
};
use crate::completion::Completion;
use std::time::Duration;

use super::{
    BTreeMap, FusedStepPlan, MixerStageNodes, PrecisionContract, StateRole, StepGraphLayout,
};
use seismic::kernel::StepNodeKind;
use seismic::precision::{
    CheckpointFailure, CheckpointKey, CheckpointLedger, DeclaredProvenance,
    DiscreteBoundaryCertificate, Finite, JointScorePerturbation, MeasuredErrorSummary,
    ObservableTarget, TieBreakLaw,
};

use super::builder::SCRATCH_ALLOC_ID_BASE;

/// Classify a checked external write buffer's allocation ID into its persistent
/// [`StateRole`]. Scratch and immutable weight namespaces are never persistent
/// state writes; any external write outside those namespaces and outside the
/// known KV/recurrent ranges is conservatively treated as a custom persistent
/// write root so no new terminal or auxiliary write site can escape coverage.
fn external_write_state_role(allocation_id: u64) -> Option<StateRole> {
    if (SCRATCH_ALLOC_ID_BASE..super::state::WEIGHT_ALLOC_ID_BASE).contains(&allocation_id)
        || (super::state::WEIGHT_ALLOC_ID_BASE..super::state::KV_PLANE_ALLOC_ID_BASE)
            .contains(&allocation_id)
    {
        return None;
    }
    if (super::state::KV_PLANE_ALLOC_ID_BASE..super::state::RECURRENT_ARENA_ALLOC_ID_BASE)
        .contains(&allocation_id)
    {
        return Some(StateRole::KvCache);
    }
    if allocation_id >= super::state::RECURRENT_ARENA_ALLOC_ID_BASE {
        return Some(StateRole::Recurrent);
    }
    Some(StateRole::Custom("external_write".into()))
}

/// Follow the typed graph backwards from every persistent write root, before
/// partitioning can fuse a readout or split an update.
///
/// Write roots are derived from BOTH:
/// 1. Checked graph effects (`StepNodeKind::KernelLaunch::external_writes`)
///    classified by disjoint physical allocation-ID namespace; and
/// 2. Typed decoder state-producing stages, including secondary pooled and
///    indexer-key producers (`PickedOwnerNodes::{pool, keys}`), selection
///    pooling, block-attention convolutions, recurrent/state-space steps, and
///    N-gram history updates.
///
/// The marking walk asserts that graph node IDs agree 1-to-1 with original
/// entry positions everywhere before taking the transitive backward closure.
pub(super) fn state_producers(
    layout: &StepGraphLayout,
    graph: &seismic::kernel::ComposedStepGraph,
) -> BTreeMap<StateRole, Vec<bool>> {
    let node_count = graph.nodes().len();
    for (position, node) in graph.nodes().iter().enumerate() {
        assert_eq!(
            node.id.0 as usize, position,
            "step graph node id {:?} disagrees with original entry position {position}",
            node.id
        );
    }
    assert_eq!(
        graph.topo_order().len(),
        node_count,
        "topological order length disagrees with step graph node count"
    );

    let mut producers = BTreeMap::new();
    let mut mark = |role: StateRole, id: super::StepNodeId| {
        let idx = id.0 as usize;
        assert!(
            idx < node_count,
            "persistent write root {:?} out of bounds for graph of {node_count} nodes",
            id
        );
        producers
            .entry(role)
            .or_insert_with(|| vec![false; node_count])[idx] = true;
    };

    // 1. Derive persistent write roots directly from checked graph effects.
    for node in graph.nodes() {
        if let StepNodeKind::KernelLaunch { external_writes, .. } = &node.kind {
            for view in external_writes {
                if let Some(role) = external_write_state_role(view.allocation_id) {
                    mark(role, node.id);
                }
            }
        }
    }

    // 2. Include all typed decoder persistent-state roots, including secondary
    //    pooled/picked indexer producers and block-attention convolutions.
    for block in &layout.blocks {
        match block.mixer {
            MixerStageNodes::BlockAttention(nodes) => {
                mark(StateRole::KvCache, nodes.kv);
                for id in [
                    nodes.key_conv,
                    nodes.value_conv,
                    nodes.post,
                    block.ffn_post.expect("FFN convolution"),
                ] {
                    mark(StateRole::ShortConv, id);
                }
            }
            MixerStageNodes::Attention(nodes) => {
                mark(StateRole::KvCache, nodes.kv);
                if let Some(id) = nodes.append {
                    mark(StateRole::KvCache, id);
                }
                if let Some(index) = nodes.selection {
                    mark(StateRole::KvCache, index.pool);
                }
                if let Some(picked) = nodes.picked {
                    if let Some(own) = picked.own {
                        mark(StateRole::KvCache, own.pool);
                        mark(StateRole::KvCache, own.keys);
                    }
                }
            }
            MixerStageNodes::ShortConv(nodes) => mark(StateRole::ShortConv, nodes.conv),
            MixerStageNodes::Recurrent(nodes) => mark(StateRole::Recurrent, nodes.step),
            MixerStageNodes::StateSpace(nodes) => mark(StateRole::Recurrent, nodes.step),
        }
        if let Some(ngram) = block.ngram {
            mark(StateRole::Recurrent, ngram.rows);
            mark(StateRole::Recurrent, ngram.apply);
        }
    }

    // 3. Transitive backward closure over every validated graph predecessor.
    for nodes in producers.values_mut() {
        for &id in graph.topo_order().iter().rev() {
            if nodes[id.0 as usize] {
                for predecessor in &graph.node(id).expect("validated step node").predecessors {
                    nodes[predecessor.0 as usize] = true;
                }
            }
        }
    }
    producers
}

/// Project the identities formed by the compiler into original step order.
/// Each [`seismic_lang::ids::StableEntryId`] digest includes transitive helper
/// dependencies, static bindings and precision, and does not depend on the
/// chosen tiling, scratch or region boundaries.
pub(super) fn producer_digests(
    producers: BTreeMap<StateRole, Vec<bool>>,
    fused: &FusedStepPlan,
) -> BTreeMap<StateRole, [u8; 32]> {
    if producers.is_empty() {
        return BTreeMap::new();
    }
    let plan = fused.region_plan();
    let unfused = fused.unfused_operator_count();
    let mut entries = vec![None; unfused];
    for (group, region) in plan.partition_plan().regions.iter().zip(&plan.regions) {
        assert_eq!(
            group.node_indices.len(),
            region.entry_identities.len(),
            "region node indices disagree with formed entry identities"
        );
        for (&index, identity) in group.node_indices.iter().zip(&region.entry_identities) {
            assert!(
                index < unfused,
                "region node index {index} exceeds unfused operator count {unfused}"
            );
            assert!(
                entries[index].replace(identity.digest().as_slice()).is_none(),
                "duplicate formed entry identity for original node index {index}"
            );
        }
    }
    producers
        .into_iter()
        .map(|(role, nodes)| {
            assert_eq!(
                nodes.len(),
                unfused,
                "state producer mask length disagrees with unfused operator count"
            );
            let ids = nodes
                .iter()
                .zip(&entries)
                .filter_map(|(&writes, id)| writes.then(|| id.expect("state producer was formed")))
                .collect::<Vec<_>>();
            (
                role,
                super::state_semantics_digest("decoder.state.producers", &ids),
            )
        })
        .collect()
}

/// Surfaces that cannot yet obtain private isolation or state-migration proof
/// under [`DecoderProgram::trial_reload`] / [`DecoderProgram::trial_precision`].
/// Every unsupported surface is rejected fail-closed before compilation or
/// resource allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnsupportedTrialSurface {
    StatefulPrecisionChange,
    ShardedMesh,
    StreamedEmbeddings,
    ExpertBank,
    PerLayerEntry,
    StoredNGram,
}

impl std::fmt::Display for UnsupportedTrialSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StatefulPrecisionChange => f.write_str(
                "changing arithmetic for persistent state requires a reset or migration",
            ),
            Self::ShardedMesh => {
                f.write_str("private mesh reload requires isolated participants and transport")
            }
            Self::StreamedEmbeddings => f.write_str(
                "the step uses a streaming service without a private snapshot (streamed embeddings)",
            ),
            Self::ExpertBank => f.write_str(
                "the step uses a streaming service without a private snapshot (expert bank)",
            ),
            Self::PerLayerEntry => f.write_str(
                "the step uses a streaming service without a private snapshot (per-layer entry)",
            ),
            Self::StoredNGram => f.write_str(
                "the step uses a streaming service without a private snapshot (stored NGram table)",
            ),
        }
    }
}

/// A concrete case for precisely one step variant. All mutable state is
/// forked together. Host metadata is borrowed for the duration of this call.
pub struct ReloadTrial<'a> {
    pub metadata: &'a StepLaunchMetadata,
    pub state: &'a StateBindings,
}

/// Expected bytes for one case, in its declared readout and state layout.
/// An omitted result must also be absent at execution. State covers entire
/// planes and arenas, including padding and untouched rows.
#[derive(Default)]
pub struct TrialReference<'a> {
    pub logits: Option<&'a [u8]>,
    pub features: Option<&'a [u8]>,
    pub selection: Option<&'a [u8]>,
    pub history: &'a [Vec<u8>],
    pub recurrent: &'a [Vec<u8>],
}

/// An ordered private transition. Both branches observe the computed bytes.
/// Only a successful commit supplies the state for the next transition.
pub enum ReplayStep<'a> {
    Commit(&'a StepLaunchMetadata, TrialReference<'a>),
    Rollback(&'a StepLaunchMetadata, TrialReference<'a>),
}

enum TrialOrigin<'a> {
    Continue(&'a StateBindings),
    Fork(&'a StateBindings),
}

struct TrialScope<'a> {
    sources: &'a HashMap<String, &'static str>,
    trials: &'a [ReloadTrial<'a>],
    ordinal: usize,
}

/// A match for one concrete execution against an externally declared
/// reference. The borrow cannot be detached from that pin's observation.
/// It says nothing about other inputs or the independence of the supplied
/// oracle, and cannot become a proof of exact source semantics.
pub struct MatchedTrial<'a>(&'a TrialObservation<'a>);

impl<'a> MatchedTrial<'a> {
    pub fn observation(&self) -> &'a TrialObservation<'a> {
        self.0
    }
}

/// Bind a reference to the complete source override set, arithmetic contract,
/// and ordered input cases before calling `trial_reload` or `trial_precision`.
/// Every concrete observation is recorded into a [`CheckpointLedger`] and
/// authoritatively verified via [`CheckpointLedger::verify`] before the
/// caller's additional veto. Duplicate or skipped ordinals fail closed.
pub fn with_trial_reference<'a>(
    replacements: &'a [(&'a str, &'a str)],
    precision: &'a PrecisionContract,
    trials: &'a [ReloadTrial<'a>],
    expected: &'a [TrialReference<'a>],
    mut evaluate: impl FnMut(MatchedTrial<'_>) -> Result<(), String> + 'a,
) -> impl FnMut(&TrialObservation<'_>) -> Result<(), String> + 'a {
    let sources: BTreeMap<_, _> = replacements.iter().copied().collect();
    let mut ledger = CheckpointLedger::new(precision.clone(), DeclaredProvenance::default());
    let mut verified_steps = std::collections::BTreeSet::new();
    move |trial| {
        let scope = &trial.scope;
        if !std::ptr::eq(trials, scope.trials)
            || expected.len() != trials.len()
            || precision != trial.precision
            || sources.len() != replacements.len()
            || sources.len() != scope.sources.len()
            || !scope
                .sources
                .iter()
                .all(|(name, body)| sources.get(name.as_str()) == Some(body))
        {
            return Err("reference does not cover this trial cohort".into());
        }
        if !verified_steps.insert(scope.ordinal) {
            return Err(format!(
                "duplicate observation for trial ordinal {}",
                scope.ordinal
            ));
        }
        expected[scope.ordinal].record_into_ledger(&mut ledger, scope.ordinal as u64, trial)?;
        ledger
            .verify()
            .map_err(|failures| format_checkpoint_failures(&failures))?;
        evaluate(MatchedTrial(trial))
    }
}

fn trial_logits_target() -> ObservableTarget {
    ObservableTarget::ResultLeaf(vec![0])
}

fn trial_features_target() -> ObservableTarget {
    ObservableTarget::ResultLeaf(vec![1])
}

fn trial_selection_target() -> ObservableTarget {
    ObservableTarget::ResultLeaf(vec![2])
}

fn trial_token_rows_target() -> ObservableTarget {
    ObservableTarget::ResultLeaf(vec![3])
}

fn trial_history_target(index: usize) -> ObservableTarget {
    ObservableTarget::MutableParam(index as u32)
}

fn trial_recurrent_target(index: usize) -> ObservableTarget {
    ObservableTarget::Checkpoint(index as u32)
}

fn trial_step_verified_target() -> ObservableTarget {
    ObservableTarget::Checkpoint(u32::MAX)
}

fn decode_f32_le(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "floating checkpoint byte length {} is not a multiple of 4",
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

fn certify_readout_selection_boundary(
    expected_selection: &[u8],
    actual_selection: &[u8],
    expected_logits: Option<&[u8]>,
    actual_logits: Option<&[u8]>,
    readout: &super::bind::ReadoutSelection,
    exact_required: bool,
) -> Result<DiscreteBoundaryCertificate, String> {
    if expected_selection != actual_selection {
        return Err("observed token selection disagrees with declared reference".into());
    }
    if expected_selection.is_empty() || !expected_selection.len().is_multiple_of(8) {
        return Err(format!(
            "selection byte length {} is not a positive multiple of 8",
            expected_selection.len()
        ));
    }
    let (Some(exp_bytes), Some(act_bytes)) = (expected_logits, actual_logits) else {
        return Err(
            "missing paired logit score evidence; cannot certify argmax discrete-boundary stability"
                .into(),
        );
    };
    let ref_logits = decode_f32_le(exp_bytes)?;
    let act_logits = decode_f32_le(act_bytes)?;
    if ref_logits.len() != act_logits.len() {
        return Err(format!(
            "logit length mismatch ({} vs {}) prevents discrete-boundary certification",
            ref_logits.len(),
            act_logits.len()
        ));
    }
    let num_rows = expected_selection.len() / 8;
    if ref_logits.is_empty() || !ref_logits.len().is_multiple_of(num_rows) {
        return Err(format!(
            "logit vector length {} is not divisible by {num_rows} selected rows",
            ref_logits.len()
        ));
    }
    let vocab = ref_logits.len() / num_rows;
    let mut min_margin = f64::INFINITY;
    for row in 0..num_rows {
        let off = row * 8;
        let selected_tok = i32::from_le_bytes([
            expected_selection[off],
            expected_selection[off + 1],
            expected_selection[off + 2],
            expected_selection[off + 3],
        ]);
        let status = i32::from_le_bytes([
            expected_selection[off + 4],
            expected_selection[off + 5],
            expected_selection[off + 6],
            expected_selection[off + 7],
        ]);
        if status != 0 || selected_tok < 0 || (selected_tok as usize) >= vocab {
            return Err(format!(
                "selection row {row} has non-certifiable token={selected_tok}, status={status}"
            ));
        }
        let ref_row = &ref_logits[row * vocab..(row + 1) * vocab];
        let act_row = &act_logits[row * vocab..(row + 1) * vocab];
        let mask_idx = readout.mask_rows.get(row).copied().unwrap_or(-1);
        let mask_words = if mask_idx >= 0 {
            readout.masks.get(mask_idx as usize).map(|m| m.as_ref())
        } else {
            None
        };
        let mut active_scores = Vec::with_capacity(vocab);
        let mut active_deltas = Vec::with_capacity(vocab);
        let mut selected_pos = None;
        let mut all_zero_delta = true;
        for tok in 0..vocab {
            let allowed = match mask_words {
                Some(words) => words
                    .get(tok / 32)
                    .is_some_and(|w| ((w >> (tok % 32)) & 1) != 0),
                None => true,
            };
            if !allowed {
                continue;
            }
            if tok == selected_tok as usize {
                selected_pos = Some(active_scores.len());
            }
            let r = f64::from(ref_row[tok]);
            let a = f64::from(act_row[tok]);
            let delta = a - r;
            if !delta.is_finite() {
                return Err(format!("non-finite logit delta on row {row} token {tok}"));
            }
            if delta != 0.0 {
                all_zero_delta = false;
            }
            active_scores.push(r);
            active_deltas.push(delta);
        }
        let Some(winner_pos) = selected_pos else {
            return Err(format!(
                "selected token {selected_tok} on row {row} is excluded by active readout mask"
            ));
        };
        if !all_zero_delta && exact_required {
            return Err(format!(
                "selection row {row} has non-zero logit perturbation under mandatory exact routing"
            ));
        }
        let perturbation = if all_zero_delta {
            JointScorePerturbation::zero(active_scores.len())
        } else {
            let max_abs_delta = active_deltas
                .iter()
                .map(|d| d.abs())
                .fold(0.0_f64, f64::max);
            let lo = Finite::new(-max_abs_delta)?;
            let hi = Finite::new(max_abs_delta)?;
            JointScorePerturbation::IndependentIntervals(vec![(lo, hi); active_scores.len()])
        };
        let cert = DiscreteBoundaryCertificate::certify_top_k(
            &active_scores,
            &[winner_pos],
            &perturbation,
            TieBreakLaw::LowestIndex,
            false,
        )?;
        if let DiscreteBoundaryCertificate::StableTopK { min_margin: m, .. } = cert {
            if m < min_margin {
                min_margin = m;
            }
        }
    }
    Ok(DiscreteBoundaryCertificate::StableTopK {
        min_margin: if min_margin.is_finite() { min_margin } else { 0.0 },
        order_within_selected_certified: false,
    })
}

fn record_buffer_checkpoint(
    ledger: &mut CheckpointLedger,
    key: CheckpointKey,
    expected: &[u8],
    actual: &[u8],
    is_f32_float: bool,
) -> Result<(), String> {
    let exact = !is_f32_float || ledger.contract().exact_for(&key.target, ledger.provenance());
    if exact || expected.len() != actual.len() {
        ledger.declare_exact_status(key.clone(), 0)?;
        let mismatch = i64::from(expected != actual);
        ledger.record_exact_status(&key, mismatch)?;
        return Ok(());
    }
    let reference = decode_f32_le(expected)?;
    let candidate = decode_f32_le(actual)?;
    ledger.declare_numerical(key.clone(), seismic::DType::F32, None, None)?;
    let summary =
        MeasuredErrorSummary::observe_use_f32(&key.target, seismic::DType::F32, &reference, &candidate)?;
    ledger.record_numerical(&key, summary)
}

fn format_checkpoint_failures(failures: &[CheckpointFailure]) -> String {
    if let Some(first) = failures.first() {
        match first {
            CheckpointFailure::StatusMismatch { key, .. }
            | CheckpointFailure::BoundViolated { key, .. }
            | CheckpointFailure::DomainMismatch { key, .. }
            | CheckpointFailure::MissingObservation(key)
            | CheckpointFailure::UnestablishedEvidence(key) => {
                if key.target == trial_logits_target()
                    || key.target == trial_features_target()
                    || key.target == trial_selection_target()
                {
                    return format!("trial readout differs from the declared reference ({first:?})");
                }
                if key.target == trial_token_rows_target() {
                    return format!("trial token rows differ from input ({first:?})");
                }
                if let ObservableTarget::MutableParam(idx) = key.target {
                    return format!("trial history plane {idx} differs from reference ({first:?})");
                }
                if let ObservableTarget::Checkpoint(idx) = key.target {
                    if idx != u32::MAX {
                        return format!(
                            "trial recurrent arena {idx} differs from reference ({first:?})"
                        );
                    }
                }
            }
            CheckpointFailure::EmptyLedger => {
                return "trial checkpoint ledger is empty".into();
            }
            CheckpointFailure::DiscreteBoundaryUncertified { site, reason } => {
                return format!("discrete boundary at {site}: {reason}");
            }
        }
    }
    format!("trial checkpoint ledger verification failed: {failures:?}")
}

impl TrialReference<'_> {
    fn record_into_ledger(
        &self,
        ledger: &mut CheckpointLedger,
        step: u64,
        trial: &TrialObservation<'_>,
    ) -> Result<(), String> {
        let demand = trial.metadata.readout.demand;
        if demand.is_empty() && self.history.is_empty() && self.recurrent.is_empty() {
            return Err("trial has no reference observable".into());
        }
        if demand.computes_features() != self.features.is_some()
            || demand.contains(super::Demand::LOGITS) != self.logits.is_some()
            || demand.contains(super::Demand::SELECT) != self.selection.is_some()
        {
            return Err("trial reference does not cover the requested readout".into());
        }
        let rows = trial.readout.and_then(|readout| readout.token_rows.as_ref());
        if rows.is_some() != self.selection.is_some() {
            return Err("trial token rows disagree with selection demand".into());
        }
        if self.history.len() != trial.state.kv_planes.len()
            || self.recurrent.len() != trial.state.recurrent_arenas.len()
        {
            return Err("trial reference does not cover all state".into());
        }

        let mut version = 0u64;
        let mut next_key = |target: ObservableTarget| {
            let key = CheckpointKey::new(step, 0, version, target);
            version += 1;
            key
        };

        let mut actual_logits_buf: Option<Vec<u8>> = None;
        if let Some(expected_logits) = self.logits {
            let actual = trial
                .logits()?
                .ok_or_else(|| "trial readout missing requested logits".to_string())?;
            let is_f32 = trial
                .readout
                .and_then(|r| r.logits.as_ref())
                .is_some_and(|t| t.tensor().element() == seismic::Element::f32());
            record_buffer_checkpoint(
                ledger,
                next_key(trial_logits_target()),
                expected_logits,
                &actual,
                is_f32,
            )?;
            if is_f32 {
                actual_logits_buf = Some(actual);
            }
        }
        if let Some(expected_features) = self.features {
            let actual = trial
                .features()?
                .ok_or_else(|| "trial readout missing requested features".to_string())?;
            let is_f32 = trial
                .readout
                .is_some_and(|r| r.features.tensor().element() == seismic::Element::f32());
            record_buffer_checkpoint(
                ledger,
                next_key(trial_features_target()),
                expected_features,
                &actual,
                is_f32,
            )?;
        }
        if let Some(expected_selection) = self.selection {
            let actual = trial
                .selection()?
                .ok_or_else(|| "trial readout missing requested selection".to_string())?;
            record_buffer_checkpoint(
                ledger,
                next_key(trial_selection_target()),
                expected_selection,
                &actual,
                false,
            )?;
            let exact_selection = ledger.contract().is_exact()
                || ledger
                    .contract()
                    .exact_for(&trial_selection_target(), ledger.provenance());
            let site = format!("decoder.readout.select.step_{step}");
            let reason = "token selection crosses a discrete argmax/sampling boundary; stability z_i - z_j > sup(e_j - e_i) must be certified under joint perturbation";
            if exact_selection {
                ledger.mark_mandatory_exact_discrete_boundary(site.clone(), reason);
            } else {
                ledger.mark_discrete_boundary(site.clone(), reason);
            }
            if let Ok(cert) = certify_readout_selection_boundary(
                expected_selection,
                &actual,
                self.logits,
                actual_logits_buf.as_deref(),
                &trial.metadata.readout,
                exact_selection,
            ) {
                ledger.certify_discrete_boundary(&site, cert)?;
            }
        }
        if let Some(rows) = rows {
            let TokenInput::Host(tokens) = &trial.metadata.tokens else {
                unreachable!("private trials require host tokens")
            };
            let actual = rows.tensor().read_to_host().map_err(|e| e.to_string())?;
            let expected: Vec<u8> = (0..trial.metadata.row_class.rows())
                .flat_map(|row| tokens.get(row).copied().unwrap_or(-1).to_le_bytes())
                .collect();
            record_buffer_checkpoint(
                ledger,
                next_key(trial_token_rows_target()),
                &expected,
                &actual,
                false,
            )?;
        }
        for (i, expected) in self.history.iter().enumerate() {
            let actual = trial.history_plane(i)?;
            let is_f32 = trial.state.kv_planes[i].binding.tensor().element()
                == seismic::Element::f32();
            record_buffer_checkpoint(
                ledger,
                next_key(trial_history_target(i)),
                expected,
                &actual,
                is_f32,
            )?;
        }
        for (i, expected) in self.recurrent.iter().enumerate() {
            let actual = trial.recurrent_arena(i)?;
            let is_f32 = trial.state.recurrent_arenas[i].binding.tensor().element()
                == seismic::Element::f32();
            record_buffer_checkpoint(
                ledger,
                next_key(trial_recurrent_target(i)),
                expected,
                &actual,
                is_f32,
            )?;
        }
        Ok(())
    }
}

/// A completed private execution. The evaluator can read the result, never
/// acquire a serving output lease, a state binding, or a publication right.
pub struct TrialObservation<'a> {
    scope: TrialScope<'a>,
    pub family: &'a FamilyId,
    pub generation: GenerationId,
    pub code_digest: [u8; 32],
    pub metadata: &'a StepLaunchMetadata,
    pub precision: &'a PrecisionContract,
    /// Time spent copying mutable inputs for this comparison.
    pub snapshot: Duration,
    /// Host setup and fresh binding, after the snapshot and before first issue.
    pub preparation: Duration,
    /// Wall time from the start of submission through observed completion.
    /// Includes host submission and waiting. This is a cold trial, not device time.
    pub submission_to_completion: Duration,
    readout: Option<&'a TargetReadoutGraphResult>,
    state: &'a StateBindings,
}

impl TrialObservation<'_> {
    pub fn logits(&self) -> Result<Option<Vec<u8>>, String> {
        self.readout
            .and_then(|r| r.logits.as_ref())
            .map(|logits| logits.tensor().read_to_host().map_err(|e| e.to_string()))
            .transpose()
    }

    pub fn features(&self) -> Result<Option<Vec<u8>>, String> {
        self.readout
            .map(|r| {
                r.features
                    .tensor()
                    .read_to_host()
                    .map_err(|e| e.to_string())
            })
            .transpose()
    }

    pub fn selection(&self) -> Result<Option<Vec<u8>>, String> {
        self.readout
            .and_then(|r| r.selected.as_ref())
            .map(|selected| {
                selected.read_selected_to_host().map_err(|e| e.to_string())
            })
            .transpose()
    }

    pub fn history_plane(&self, index: usize) -> Result<Vec<u8>, String> {
        self.state
            .kv_planes
            .get(index)
            .ok_or_else(|| format!("missing history plane {index}"))?
            .binding
            .tensor()
            .read_to_host()
            .map_err(|e| e.to_string())
    }

    pub fn recurrent_arena(&self, index: usize) -> Result<Vec<u8>, String> {
        self.state
            .recurrent_arenas
            .get(index)
            .ok_or_else(|| format!("missing recurrent arena {index}"))?
            .binding
            .tensor()
            .read_to_host()
            .map_err(|e| e.to_string())
    }
}

impl DecoderProgram {
    /// A direct candidate may only reinstall the same executable. A caller
    /// cannot bless another candidate by copying a public compatibility key.
    pub(super) fn require_admitted_replacement(
        &self,
        family: &FamilyId,
        candidate: &CandidateGeneration<CompiledRowPlan>,
    ) -> Result<(), TargetReloadError> {
        let active = self.generation_registry.pin_current(family)?;
        if active.compatibility_key() != &candidate.compatibility_key {
            return Err(GenerationError::IncompatibleReload {
                active: active.generation_id(),
                reason: "candidate changed the admitted binding or state contract".into(),
            }
            .into());
        }
        // A capture policy may change while executing precisely the same
        // launches. A different image, launch ABI or typed input is a new trial.
        if !seismic::step::decoder::owns_selection(&self.device, &candidate.payload.fused_plan)
            || !active.payload().singleton_entries().eq(candidate.payload.singleton_entries())
            || (active.payload().code_digest != candidate.payload.code_digest
                && active.payload().code_digest != candidate.payload.fused_plan.selected_code_digest(
                    active.payload().fused_plan.graph().is_graph_captured(),
                ))
            || candidate.graph_compat_digest != GraphCompatDigest(candidate.payload.code_digest)
        {
            return Err(TargetReloadError::Trial(
                "a changed executable requires a private trial of the entire source closure".into(),
            ));
        }
        Ok(())
    }

    /// Replace a complete set of authored entry modules. Supply at least one
    /// concrete trial per live variant, including distinct masks. Compilation,
    /// the private cache, and all evaluations are discarded on any failure.
    /// An untested cold variant must be included in a subsequent trial.
    /// A callback accepts or vetoes publication. To require observed bit
    /// agreement with an independent case, use [`with_trial_reference`].
    pub fn trial_reload(
        &mut self,
        replacements: &[(&str, &'static str)],
        trials: &[ReloadTrial<'_>],
        resources: Option<Arc<dyn std::any::Any + Send + Sync>>,
        evaluate: impl FnMut(&TrialObservation<'_>) -> Result<(), String>,
    ) -> Result<PublishReceipt, TargetReloadError> {
        self.trial_cohort(Self::trial_sources(replacements)?, self.precision.clone(), trials, None, resources, evaluate)
    }

    /// Check one finite history against a declared reference at every
    /// transition using [`CheckpointLedger::verify`]. The initial binding is
    /// snapshotted once. Each commit feeds **candidate-produced state** forward
    /// (never resetting to reference state between steps). A rollback runs on a
    /// fork of that prefix. Any fault, intermediate checkpoint violation, or
    /// missing observation aborts publication.
    pub fn trial_replay(
        &mut self,
        replacements: &[(&str, &'static str)],
        initial: &StateBindings,
        steps: &[ReplayStep<'_>],
        resources: Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) -> Result<PublishReceipt, TargetReloadError> {
        let trials: Vec<_> = steps
            .iter()
            .map(|step| {
                let (ReplayStep::Commit(metadata, _) | ReplayStep::Rollback(metadata, _)) = step;
                ReloadTrial {
                    metadata,
                    state: initial,
                }
            })
            .collect();
        self.trial_cohort(
            Self::trial_sources(replacements)?,
            self.precision.clone(),
            &trials,
            Some(steps),
            resources,
            |_| Ok(()),
        )
    }

    fn trial_sources(
        replacements: &[(&str, &'static str)],
    ) -> Result<HashMap<String, &'static str>, TargetReloadError> {
        let mut sources = HashMap::new();
        for &(name, module) in replacements {
            if sources.insert(name.to_owned(), module).is_some() {
                return Err(TargetReloadError::Trial(format!("more than one replacement for {name}")));
            }
        }
        Ok(sources)
    }

    /// Trial the existing source closure under a new arithmetic contract.
    /// Every live mask, selection and shape remains usable until the whole
    /// cohort succeeds. Resident histories need a reset or migration first.
    pub fn trial_precision(
        &mut self,
        precision: PrecisionContract,
        trials: &[ReloadTrial<'_>],
        resources: Option<Arc<dyn std::any::Any + Send + Sync>>,
        evaluate: impl FnMut(&TrialObservation<'_>) -> Result<(), String>,
    ) -> Result<PublishReceipt, TargetReloadError> {
        self.trial_cohort(self.source_overrides.clone(), precision, trials, None, resources, evaluate)
    }

    /// Fail closed on every surface that lacks private state isolation,
    /// participant isolation, or a proved state-migration boundary.
    fn certify_trial_surface(
        &self,
        precision: &PrecisionContract,
    ) -> Result<(), TargetReloadError> {
        let has_persistent_state = self.support.has_attention
            || self.support.has_short_conv
            || self.support.has_gated_delta
            || self.support.has_state_space
            || self.support.has_ngram;
        let unsupported = if *precision != self.precision && has_persistent_state {
            Some(UnsupportedTrialSurface::StatefulPrecisionChange)
        } else if self.plan.shard().is_some() {
            Some(UnsupportedTrialSurface::ShardedMesh)
        } else if self.weights.embedding_table.is_streamed() {
            Some(UnsupportedTrialSurface::StreamedEmbeddings)
        } else if self.expert_bank.is_some() {
            Some(UnsupportedTrialSurface::ExpertBank)
        } else if self.per_layer.is_some() {
            Some(UnsupportedTrialSurface::PerLayerEntry)
        } else if self
            .ngram_tables
            .iter()
            .flatten()
            .any(|t| t.stored.is_some())
        {
            Some(UnsupportedTrialSurface::StoredNGram)
        } else {
            None
        };
        if let Some(surface) = unsupported {
            return Err(TargetReloadError::Trial(surface.to_string()));
        }
        Ok(())
    }

    fn trial_cohort(
        &mut self,
        sources: HashMap<String, &'static str>,
        precision: PrecisionContract,
        trials: &[ReloadTrial<'_>],
        replay: Option<&[ReplayStep<'_>]>,
        resources: Option<Arc<dyn std::any::Any + Send + Sync>>,
        mut evaluate: impl FnMut(&TrialObservation<'_>) -> Result<(), String>,
    ) -> Result<PublishReceipt, TargetReloadError> {
        use TargetReloadError::Trial;
        self.certify_trial_surface(&precision)?;
        if trials.is_empty() {
            return Err(Trial("no private executions supplied".into()));
        }
        let mut keys = Vec::new();
        let mut indexes = HashMap::new();
        let mut cases = Vec::with_capacity(trials.len());
        for case in trials {
            if !matches!(&case.metadata.tokens, TokenInput::Host(_)) {
                return Err(Trial("a trial must use private host token input".into()));
            }
            let input = StepUploadView::from_metadata(case.metadata);
            let selection = input
                .admit_selection_with_masks(
                    &self.geometry,
                    &self.plan,
                    &case.metadata.readout.masks,
                )
                .map_err(Trial)?;
            let key = self
                .admitted_plan_key(
                    &input,
                    selection,
                    StepSource::Direct,
                    Some(super::StepStateSource::Direct(case.state)),
                    &precision,
                )
                .map_err(Trial)?;
            let index = *indexes.entry(key.clone()).or_insert_with(|| {
                keys.push(key);
                keys.len() - 1
            });
            cases.push((index, selection));
        }
        let mut cache = FormedRegionCompileCache::new();
        let mut candidates = Vec::with_capacity(keys.len());
        let mut registrations = HashMap::with_capacity(keys.len());
        for key in keys {
            let plan = self.form_row_plan(&key, &sources, None, &mut cache)?;
            let candidate = self.candidate(&key, plan, resources.clone());
            let family = self.family_id_for_key(&key);
            registrations.insert(key, family.clone());
            candidates.push((family, candidate));
        }
        for name in sources.keys() {
            if !candidates.iter().any(|(_, candidate)| {
                candidate
                    .payload
                    .singleton_entries()
                    .any(|entry| entry.entry() == name)
            }) {
                return Err(Trial(format!(
                    "replacement {name} is absent from the trial cohort"
                )));
            }
        }
        // Verify that no direct edit or transitive helper input altered the
        // formed producer digest of any live persistent-state role.
        for (family, candidate) in &candidates {
            if let Ok(active) = self.generation_registry.pin_current(family) {
                if active.payload().state_producers != candidate.payload.state_producers {
                    return Err(Trial(
                        "changing persistent state producers (including transitive helper inputs) requires a reset or migration".into(),
                    ));
                }
            }
        }

        let registry = Arc::clone(&self.generation_registry);
        let staged = if precision == self.precision {
            registry.stage_atomic_group(candidates)
        } else {
            registry.stage_stateless_precision_change(candidates, &super::canonical_precision_tag(&precision))
        }.map_err(|error| match error {
            GenerationError::MissingTrialMember(_) => Trial(error.to_string()),
            other => TargetReloadError::Generation(other),
        })?;
        let mut cohort_ledger =
            CheckpointLedger::new(precision.clone(), DeclaredProvenance::default());
        if self.support.has_routed_ffn {
            if precision.is_exact() || precision.has_any_exact_observable() {
                cohort_ledger.mark_mandatory_exact_discrete_boundary(
                    "decoder.routed_ffn",
                    "MoE expert routing crosses a mandatory exact top-k boundary; stability z_i - z_j > sup(e_j - e_i) must be certified and cannot be waived empirically",
                );
            } else {
                cohort_ledger.mark_discrete_boundary(
                    "decoder.routed_ffn",
                    "MoE expert routing crosses a discrete top-k boundary; requires joint score-perturbation stability certification or all reachable continuations proved",
                );
            }
        }
        let expected_trials = trials.len();
        let evaluated = staged.trial(|pins| {
            let history = replay
                .map(|steps| {
                    trials[0]
                        .state
                        .isolated(&self.charges)
                        .map(|prefix| (prefix, steps))
                })
                .transpose()
                .map_err(Trial)?;
            let mut verified_steps = 0usize;
            for (ordinal, (idx, selection)) in cases.into_iter().enumerate() {
                let (family, pin) = &pins[idx];
                let (origin, replay_ref) = match &history {
                    None => (TrialOrigin::Fork(trials[ordinal].state), None),
                    Some((prefix, steps)) => match &steps[ordinal] {
                        ReplayStep::Commit(_, expected) => {
                            (TrialOrigin::Continue(prefix), Some(expected))
                        }
                        ReplayStep::Rollback(_, expected) => {
                            (TrialOrigin::Fork(prefix), Some(expected))
                        }
                    },
                };
                self.evaluate_trial(
                    family,
                    pin,
                    TrialScope {
                        sources: &sources,
                        trials,
                        ordinal,
                    },
                    selection,
                    origin,
                    replay_ref,
                    &mut cohort_ledger,
                    &mut evaluate,
                )?;
                verified_steps += 1;
            }
            if verified_steps != expected_trials {
                return Err(Trial(format!(
                    "trial promotion blocked: verified {verified_steps} of {expected_trials} declared steps"
                )));
            }
            cohort_ledger
                .verify()
                .map_err(|failures| Trial(format_checkpoint_failures(&failures)))?;
            Ok::<(), TargetReloadError>(())
        })?;
        let receipt = evaluated.publish()?;
        self.registered_families = registrations;
        self.source_overrides = sources;
        self.precision = precision;
        self.region_cache = cache;
        Ok(receipt)
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_trial(
        &mut self,
        family: &FamilyId,
        pin: &GenerationPin<CompiledRowPlan>,
        scope: TrialScope<'_>,
        selection: AdmittedSelectionPlan,
        origin: TrialOrigin<'_>,
        replay_reference: Option<&TrialReference<'_>>,
        cohort_ledger: &mut CheckpointLedger,
        evaluate: &mut impl FnMut(&TrialObservation<'_>) -> Result<(), String>,
    ) -> Result<(), TargetReloadError> {
        use TargetReloadError::Trial;
        let ordinal = scope.ordinal;
        let case = &scope.trials[ordinal];
        let started = Instant::now();
        let fork;
        let state = match origin {
            TrialOrigin::Continue(prefix) => prefix,
            TrialOrigin::Fork(parent) => {
                fork = parent.isolated(&self.charges).map_err(Trial)?;
                &fork
            }
        };
        let isolated = Instant::now();
        let input = StepUploadView::from_metadata(case.metadata);
        let mut outcome = self
            .submit_pinned(
                pin.clone_pin(),
                &input,
                selection,
                state,
                &case.metadata.readout.masks,
                ordinal as u64 + 1,
                StepSource::Direct,
                None,
                None,
                CollectivePrecisionPolicy::DeterministicF32,
            )
            .map_err(|err| Trial(err.to_string()))?;
        outcome
            .completion
            .result()
            .map_err(|err| Trial(err.to_string()))?;
        let completed = Instant::now();
        let compiled = pin.payload();
        let observation = TrialObservation {
            scope,
            family,
            generation: pin.generation_id(),
            code_digest: compiled.code_digest,
            metadata: case.metadata,
            precision: &compiled.precision,
            snapshot: isolated.duration_since(started),
            preparation: outcome.commits.first.duration_since(isolated),
            submission_to_completion: completed.duration_since(outcome.commits.first),
            readout: outcome.readout.as_ref(),
            state,
        };
        let step_key = CheckpointKey::new(ordinal as u64, 1, 0, trial_step_verified_target());
        cohort_ledger
            .declare_exact_status(step_key.clone(), 0)
            .map_err(Trial)?;
        if let Some(expected) = replay_reference {
            expected
                .record_into_ledger(cohort_ledger, ordinal as u64, &observation)
                .map_err(|error| Trial(format!("replay step {ordinal}: {error}")))?;
        }
        evaluate(&observation).map_err(Trial)?;
        cohort_ledger
            .record_exact_status(&step_key, 0)
            .map_err(Trial)?;
        cohort_ledger.verify().map_err(|failures| {
            let formatted = format_checkpoint_failures(&failures);
            if replay_reference.is_some() {
                Trial(format!("replay step {ordinal}: {formatted}"))
            } else {
                Trial(formatted)
            }
        })?;
        drop(outcome);

        // The immutable executable is promoted, never an old binding to
        // trial pages. The next bind must receive the serving state and a
        // fresh output lease. No completion or output escaped comparison.
        compiled.output_pool.discard_idle();
        let mut runtime = compiled
            .runtime
            .lock()
            .expect("compiled row plan runtime lock");
        for slot in runtime.slots.iter_mut().flatten() {
            slot.template = None;
            slot.last_in_flight = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::step::{KernelNodeSpec, StepGraphComposer, dense_geometry_key};
    use crate::operators::compiled::{PickedOwnerNodes, PickedStageNodes};
    use crate::programs::decoder::builder::{
        BlockStageNodes, RouterProbeNodes, ScratchSlots, SelectionMode,
    };
    use crate::programs::decoder::{AttentionFullStageNodes, RowClass, append_entry_stage};
    use magnitude_batching::Demand;
    use seismic::kernel::{
        ComposedStepGraphBuilder, NodeWorkloadMetrics, ScratchSlotId, StepLaunchNode, StepNodeId,
    };
    use seismic::{DeviceId, Element};

    fn empty_scratch() -> ScratchSlots {
        ScratchSlots {
            hidden: ScratchSlotId(0),
            streams: None,
            qkv: None,
            attn_out: None,
            attention_selection: None,
            ffn_inter: None,
            routed_routes: None,
            routed_group: None,
            routed_inter: None,
            parallel_dense_out: None,
            parallel_routed_out: None,
            per_layer_rows: None,
            per_layer_inter: None,
            ngram_indices: None,
            ngram_gathered: None,
            ngram_gated: None,
            readout_features: None,
            progressive_readout: None,
            logits: None,
            selection_logits: None,
            sampled_tokens: None,
            total_scratch_bytes: 0,
        }
    }

    fn minimal_layout(
        entry: super::super::EntryStageNodes,
        blocks: Vec<BlockStageNodes>,
    ) -> StepGraphLayout {
        let entry_node = entry.tail();
        StepGraphLayout {
            block_attention: None,
            owned_experts: None,
            reductions: Vec::new(),
            row_class: RowClass::Decode { segments: 1 },
            demand: Demand::LOGITS,
            selection_mode: SelectionMode::None,
            topology_key: GraphCompatDigest([0u8; 32]),
            scratch: empty_scratch(),
            entry,
            entry_repeat: None,
            entry_per_layer_proj: None,
            entry_per_layer_inputs: None,
            entry_node,
            blocks,
            exit_stream_mix: None,
            exit_stream_collapse: None,
            readout_sample: None,
            readout_shape_node: None,
            readout_node: None,
            sample_node: None,
        }
    }

    #[test]
    fn state_producers_derives_roots_from_checked_external_writes_and_secondary_pooled_sites() {
        let dev = DeviceId(0);
        let wl = || NodeWorkloadMetrics::default();
        let mut composer = StepGraphComposer::new(dev, false);

        let entry = append_entry_stage(&mut composer, "test", vec![], None, wl(), None, 0)
            .expect("entry stage");
        let entry_id = entry.tail();

        // Main attention projection + secondary pooled/picked indexer + KV + output.
        let attn_proj = composer
            .add_kernel_node(KernelNodeSpec::new("attn_proj", dev, vec![entry_id], wl()))
            .unwrap();
        let picked_query = composer
            .add_kernel_node(KernelNodeSpec::new("picked_query", dev, vec![entry_id], wl()))
            .unwrap();
        let picked_own_proj = composer
            .add_kernel_node(KernelNodeSpec::new("picked_own_proj", dev, vec![entry_id], wl()))
            .unwrap();
        let picked_own_pool = composer
            .add_kernel_node(KernelNodeSpec::new(
                "picked_own_pool",
                dev,
                vec![picked_own_proj],
                wl(),
            ))
            .unwrap();
        let picked_own_key_proj = composer
            .add_kernel_node(KernelNodeSpec::new(
                "picked_own_key_proj",
                dev,
                vec![entry_id],
                wl(),
            ))
            .unwrap();
        let picked_own_keys = composer
            .add_kernel_node(KernelNodeSpec::new(
                "picked_own_keys",
                dev,
                vec![picked_own_key_proj],
                wl(),
            ))
            .unwrap();
        let picked_score = composer
            .add_kernel_node(KernelNodeSpec::new(
                "picked_score",
                dev,
                vec![picked_query, picked_own_pool, picked_own_keys],
                wl(),
            ))
            .unwrap();
        let picked_topk = composer
            .add_kernel_node(KernelNodeSpec::new("picked_topk", dev, vec![picked_score], wl()))
            .unwrap();
        let attn_kv = composer
            .add_kernel_node(KernelNodeSpec::new(
                "attn_kv",
                dev,
                vec![attn_proj, picked_topk],
                wl(),
            ))
            .unwrap();
        let attn_out = composer
            .add_kernel_node(KernelNodeSpec::new("attn_out", dev, vec![attn_kv], wl()))
            .unwrap();

        // Independent side-branch with checked external writes:
        // 1) recurrent arena write via external_writes,
        // 2) custom/terminal persistent write via external_writes,
        // 3) readout node with scratch-only/no persistent writes.
        let rec_helper = composer
            .add_kernel_node(KernelNodeSpec::new("rec_helper", dev, vec![entry_id], wl()))
            .unwrap();
        let mut rec_write_spec =
            KernelNodeSpec::new("rec_external_write", dev, vec![rec_helper], wl());
        rec_write_spec.external_writes.push(dense_geometry_key(
            super::super::state::RECURRENT_ARENA_ALLOC_ID_BASE + 3,
            Element::f32(),
            &[4],
        ));
        let rec_write = composer.add_kernel_node(rec_write_spec).unwrap();

        let mut terminal_spec =
            KernelNodeSpec::new("terminal_external_write", dev, vec![attn_out], wl());
        terminal_spec
            .external_writes
            .push(dense_geometry_key(0x0000_0000_0000_0077, Element::u32(), &[4]));
        let terminal_write = composer.add_kernel_node(terminal_spec).unwrap();

        let readout = composer
            .add_kernel_node(KernelNodeSpec::new("readout", dev, vec![attn_out], wl()))
            .unwrap();

        let graph = composer.finalize().expect("finalize graph");
        let block = BlockStageNodes {
            ffn_post: None,
            block_index: 0,
            mixer_stream_mix: None,
            mixer: MixerStageNodes::Attention(AttentionFullStageNodes {
                project: attn_proj,
                rank: None,
                absorb: None,
                grouped_output: None,
                selection: None,
                picked: Some(PickedStageNodes {
                    query: picked_query,
                    heads: None,
                    own: Some(PickedOwnerNodes {
                        project: picked_own_proj,
                        pool: picked_own_pool,
                        key_project: picked_own_key_proj,
                        keys: picked_own_keys,
                    }),
                    score: picked_score,
                    topk: picked_topk,
                    candidates: None,
                }),
                append: None,
                kv: attn_kv,
                output: attn_out,
                tail: None,
            }),
            mixer_tail: None,
            mixer_stream_join: None,
            ffn_stream_mix: None,
            router_probe: RouterProbeNodes::default(),
            ffn: None,
            ffn_tail: None,
            ffn_stream_join: None,
            per_layer: None,
            ngram: None,
        };
        let layout = minimal_layout(entry, vec![block]);
        let producers = state_producers(&layout, &graph);

        let kv = &producers[&StateRole::KvCache];
        assert!(kv[entry_id.0 as usize], "entry feeds KV");
        assert!(kv[attn_proj.0 as usize], "attn_proj feeds KV");
        assert!(kv[picked_own_proj.0 as usize], "secondary pooled proj feeds KV");
        assert!(kv[picked_own_pool.0 as usize], "secondary pooled producer feeds KV");
        assert!(kv[picked_own_key_proj.0 as usize], "secondary key proj feeds KV");
        assert!(kv[picked_own_keys.0 as usize], "secondary keys producer feeds KV");
        assert!(kv[attn_kv.0 as usize], "attn_kv writes KV");
        assert!(!kv[attn_out.0 as usize], "attn_out does not write KV");
        assert!(!kv[readout.0 as usize], "readout does not write KV");

        let rec = &producers[&StateRole::Recurrent];
        assert!(rec[rec_write.0 as usize], "checked external_writes marks recurrent root");
        assert!(rec[rec_helper.0 as usize], "transitive predecessor of recurrent write is marked");
        assert!(rec[entry_id.0 as usize], "entry feeds recurrent helper");
        assert!(!rec[readout.0 as usize], "readout does not feed recurrent");

        let custom = &producers[&StateRole::Custom("external_write".into())];
        assert!(custom[terminal_write.0 as usize], "terminal external write is covered");
        assert!(custom[attn_out.0 as usize], "predecessor of terminal external write is covered");
        assert!(!custom[readout.0 as usize], "unrelated readout is not covered");
    }

    #[test]
    #[should_panic(expected = "disagrees with original entry position")]
    fn state_producers_panics_when_node_ids_disagree_with_entry_positions() {
        let dev = DeviceId(0);
        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(5),
                name: "misindexed".into(),
                device: dev,
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        let graph = builder.finalize().unwrap();
        let mut dummy = StepGraphComposer::new(dev, false);
        let entry = append_entry_stage(
            &mut dummy,
            "dummy",
            vec![],
            None,
            NodeWorkloadMetrics::default(),
            None,
            0,
        )
        .unwrap();
        let layout = minimal_layout(entry, vec![]);
        let _ = state_producers(&layout, &graph);
    }

    #[test]
    fn unsupported_trial_surfaces_format_clear_certification_bounds() {
        assert!(UnsupportedTrialSurface::StatefulPrecisionChange
            .to_string()
            .contains("persistent state"));
        assert!(UnsupportedTrialSurface::ShardedMesh
            .to_string()
            .contains("private mesh"));
        for surface in [
            UnsupportedTrialSurface::StreamedEmbeddings,
            UnsupportedTrialSurface::ExpertBank,
            UnsupportedTrialSurface::PerLayerEntry,
            UnsupportedTrialSurface::StoredNGram,
        ] {
            assert!(surface
                .to_string()
                .contains("streaming service without a private snapshot"));
        }
    }

    #[test]
    fn trial_checkpoint_ledger_catches_multistep_candidate_state_drift_and_forbids_bypass() {
        // Multi-step candidate-state forwarding under RelativeRms(1%):
        // Constant reference = 1.0, candidate drifts +1/128 (0.78125%) per step.
        // Step 0 fits 1% once (1.0 + 1/128), step 1 feeding candidate-produced
        // state forward reaches 1.0 + 2/128 (1.5625% > 1%) and MUST fail!
        let contract = PrecisionContract::relative_rms(0.01).unwrap();
        let ref_bytes = 1.0_f32.to_le_bytes();
        let mut ledger = CheckpointLedger::new(contract.clone(), DeclaredProvenance::default());

        let mut candidate_state = 1.0_f32;
        let drift = 1.0_f32 / 128.0;

        // Step 0 (Commit): 1.0 -> 1.0 + 1/128 (0.78125% <= 1%): passes.
        candidate_state += drift;
        record_buffer_checkpoint(
            &mut ledger,
            CheckpointKey::new(0, 0, 0, trial_recurrent_target(0)),
            &ref_bytes,
            &candidate_state.to_le_bytes(),
            true,
        )
        .unwrap();
        assert!(ledger.verify().is_ok());

        // Speculative Rollback on a fork drifts +3/128 (2.34% > 1%) and fails,
        // without mutating the accepted candidate prefix (still 1.0 + 1/128).
        let mut rollback_ledger = ledger.clone();
        let rollback_state = candidate_state + 2.0 * drift;
        record_buffer_checkpoint(
            &mut rollback_ledger,
            CheckpointKey::new(1, 0, 0, trial_recurrent_target(0)),
            &ref_bytes,
            &rollback_state.to_le_bytes(),
            true,
        )
        .unwrap();
        assert!(rollback_ledger.verify().is_err());

        // Step 1 (Commit) continuing from candidate-produced state (1.0 + 1/128 -> 1.0 + 2/128):
        // exceeds 1% and MUST be caught by CheckpointLedger::verify!
        candidate_state += drift;
        record_buffer_checkpoint(
            &mut ledger,
            CheckpointKey::new(1, 0, 0, trial_recurrent_target(0)),
            &ref_bytes,
            &candidate_state.to_le_bytes(),
            true,
        )
        .unwrap();
        let err = format_checkpoint_failures(&ledger.verify().unwrap_err());
        assert!(err.contains("trial recurrent arena 0"), "{err}");

        // Unobserved declared step checkpoint blocks promotion (no unverified bypass).
        let mut gated = CheckpointLedger::new(contract, DeclaredProvenance::default());
        gated
            .declare_exact_status(
                CheckpointKey::new(0, 1, 0, trial_step_verified_target()),
                0,
            )
            .unwrap();
        assert!(matches!(
            gated.verify().unwrap_err().as_slice(),
            [CheckpointFailure::MissingObservation(_)]
        ));
    }

    #[test]
    fn trial_discrete_boundary_enforces_joint_perturbation_stability_and_blocks_waivers() {
        let pack_f32 = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let pack_sel = |tok: i32, status: i32| -> Vec<u8> {
            [tok.to_le_bytes(), status.to_le_bytes()].concat()
        };
        let readout = super::super::bind::ReadoutSelection::default();

        // 1. Wide-margin logits [5.0, 2.0, 1.0] with tiny perturbation (+0.1, -0.1, 0.0):
        //    gap = 3.0 > sup(e_j - e_i) = 0.2 -> CERTIFIED!
        let ref_wide = pack_f32(&[5.0, 2.0, 1.0]);
        let act_wide = pack_f32(&[5.1, 1.9, 1.0]);
        let sel0 = pack_sel(0, 0);
        let cert = certify_readout_selection_boundary(
            &sel0,
            &sel0,
            Some(&ref_wide),
            Some(&act_wide),
            &readout,
            false,
        )
        .expect("wide margin under small perturbation must certify");
        assert!(matches!(cert, DiscreteBoundaryCertificate::StableTopK { .. }));

        // 2. Near-tie logits [5.0, 4.95, 1.0] with perturbation 0.05 (sup = 0.10 > gap = 0.05):
        //    even though observed argmax still happened to pick token 0, stability FAILS CLOSED!
        let ref_close = pack_f32(&[5.0, 4.95, 1.0]);
        let act_close = pack_f32(&[5.05, 4.95, 1.0]);
        assert!(
            certify_readout_selection_boundary(
                &sel0,
                &sel0,
                Some(&ref_close),
                Some(&act_close),
                &readout,
                false,
            )
            .is_err(),
            "near-tie selection boundary must fail closed when gap <= sup(e_j - e_i)"
        );

        // 3. Missing logits fails closed (cannot certify discrete selection without score proof).
        assert!(certify_readout_selection_boundary(
            &sel0,
            &sel0,
            None,
            None,
            &readout,
            false,
        )
        .is_err());

        // 4. Exact mandatory routing rejects non-zero logit perturbation even with wide margin.
        assert!(certify_readout_selection_boundary(
            &sel0,
            &sel0,
            Some(&ref_wide),
            Some(&act_wide),
            &readout,
            true,
        )
        .is_err());

        // 5. CheckpointLedger::verify fails closed on uncertified decoder.routed_ffn boundary,
        //    forbids empirical waiver on mandatory exact routing, and passes once certified.
        let mut ledger = CheckpointLedger::new(
            PrecisionContract::Exact,
            DeclaredProvenance::default(),
        );
        let ck = CheckpointKey::new(0, 1, 0, trial_step_verified_target());
        ledger.declare_exact_status(ck.clone(), 0).unwrap();
        ledger.record_exact_status(&ck, 0).unwrap();
        ledger.mark_mandatory_exact_discrete_boundary(
            "decoder.routed_ffn",
            "mandatory exact MoE routing",
        );
        let err = ledger.verify().unwrap_err();
        assert!(matches!(
            err.as_slice(),
            [CheckpointFailure::DiscreteBoundaryUncertified { site, .. }]
                if site == "decoder.routed_ffn"
        ));
        assert!(ledger.attempt_empirical_waiver("decoder.routed_ffn").is_err());
        ledger
            .certify_discrete_boundary(
                "decoder.routed_ffn",
                DiscreteBoundaryCertificate::all_continuations_proved(2).unwrap(),
            )
            .unwrap();
        assert!(ledger.verify().is_ok());
    }
}
