//! Compile a full target step, bind live weights and state, and submit
//! it without blocking. A row plan retains its compiled graph and generation
//! until all submissions using it have retired.

mod trial;
pub use trial::{MatchedTrial, ReloadTrial, ReplayStep, TrialObservation, TrialReference, with_trial_reference};
pub mod bind;
pub mod builder;

mod reduction;
pub(crate) use reduction::{RankExchanges, RankParticipation};
pub mod state;

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use magnitude_batching::Demand;
use magnitude_family_contracts::Decoder;
use seismic::kernel::{
    BindingGenerations, CompiledStepPlan,
    FormedRegionCompileCache, GraphCompatDigest, StepCancellationToken,
    StepExecutionMode, StepGraphError, StepNodeId,
};
use seismic::{Device, PrecisionContract};
use seismic::DeviceId;
use seismic::step::ComposedSearchContext;
use seismic::step::{CollectiveEffectDispatcher, CollectivePrecisionPolicy};
use seismic::step::{
    ExternalPortAbi, GenerationPin, PinnedStepCompletion, PortAccess, StateRegionContract,
    StateRole, state_semantics_digest,
};

pub use seismic::step::{
    BindingCompatibilityKey, CandidateGeneration, CandidateId, FamilyId, GenerationError,
    GenerationId, GenerationRegistry, PublishReceipt,
};

use crate::completion::{Completion, CompletionWaiter, CompletionWake, DeviceCompletion, SharedOutcome};
use crate::error::DeviceError;
use crate::experts::transport::LandingOutcome;
use crate::programs::{
    CompletedTargetWork, CompletedWork, ProgramSubmission, StoredRead, SubmittedTarget,
    TargetReadoutGraphResult,
};
use crate::stored_table::{StepRows, StoredStep, StoredTable};
use crate::{
    Chain, CommitSpan, GraphOutputTensor, ResidentTarget, StateResourcePlan,
    SubmitError, TargetLaunchCore, TargetLaunchWorkspace, TargetOutput,
    TargetProgramPlan, ValidatedTargetLaunch,
};

pub use crate::native::catalog::TargetCatalog;
pub use crate::native::step::{
    FusedStepPlan, KernelNodeSpec, NodeActions, StepGraphComposer, StepProgram,
    dense_geometry_key, fuse_step_graph_with_regions,
};
pub use crate::operators::compiled::{
    AttentionFullStageNodes, AttentionStageNodes, DenseFfnStageNodes, EntryStageNodes,
    GatedDeltaStageNodes, GeneralRoutedStageNodes, NGramStageNodes, ReadoutHeadKind,
    ReadoutHeadStageNodes, ReadoutSampleStageNodes, RecurrentStageNodes, RoutedFullStageNodes,
    RoutedStageNodes, ShortConvStageNodes, StreamMixStageNodes, append_attention_full_stage,
    append_attention_stage, append_dense_ffn_stage, append_entry_stage, append_gated_delta_stage,
    append_gated_post_norm_residual_stage, append_general_routed_stage, append_moe_tail_stage,
    append_ngram_stage, append_post_norm_residual_stage, append_readout_sample_stage,
    append_readout_stage, append_recurrent_stage, append_routed_full_stage, append_routed_stage,
    append_short_conv_stage, append_stream_collapse_stage, append_stream_join_stage,
    append_stream_mix_stage, attention_append_spec_from_binding, attention_kv_spec,
    attention_kv_spec_from_binding, attention_output_spec, attention_output_spec_from_binding,
    attention_project_spec, dense_expand_spec, dense_output_spec, dense_up_spec,
    embedding_rows_spec, gated_delta_spec, gated_post_norm_residual_spec, moe_tail_spec,
    post_norm_residual_spec, project_rows_spec, readout_exact_spec, readout_features_spec,
    readout_head_spec, readout_head_spec_from_binding, readout_planes_spec, readout_refine_spec,
    readout_top_spec, routed_combine_spec, routed_expand_spec, routed_experts_spec,
    routed_experts_spec_from_routed, routed_group_spec, routed_output_spec, routed_route_spec,
    sample_rows_spec, short_conv_output_spec, short_conv_project_spec, short_conv_rows_spec,
    sublayer_tail_post_norm_spec,
};

/// Build a standard dense-KV, direct-query [`crate::AttentionBinding`] for
/// tests and synthetic model plans.
#[allow(clippy::too_many_arguments)]
pub fn dense_attention_binding(
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    width: u64,
    rotary_pairs: u64,
    activation: seismic::Element,
    weight: seismic::Element,
    kv_dtype: seismic::DType,
) -> crate::AttentionBinding {
    use crate::planning::{AttentionForm, AttentionWidths, GateSpec, KeyValueSpec, ValueSpec};
    crate::AttentionBinding {
        shape: crate::AttentionShape {
            form: AttentionForm {
                gate: GateSpec::None,
                key_value: KeyValueSpec::Fresh {
                    key: weight,
                    value: ValueSpec::Projected(weight),
                },
                query_norm: false,
                key_norm: false,
                value_norm: false,
                sinks: false,
                rotary_adjacent: false,
                rotary_trailing: false,
                output_rotary: false,
                absorbed: None,
            },
            widths: AttentionWidths {
                hidden,
                kv_heads,
                group: heads / kv_heads.max(1),
                rotary_pairs,
                width,
                picks: 0,
            },
            key_rounding: crate::RoundingArgs::NONE,
        },
        key_value_only: false,
        norm: weight,
        query: weight,
        low_rank_query: None,
        output: weight,
        activation,
        history: magnitude_state::KvCodec::Dense.spec(kv_dtype, width as usize, width as usize),
        tail: crate::SublayerTail::Residual,
        selection: None,
        grouped: None,
        picked: None,
    }
}

/// Build a K8V4 (`AffineK8`/`AffineV4`) interleaved-gate [`crate::AttentionBinding`]
/// for tests and synthetic model plans.
#[allow(clippy::too_many_arguments)]
pub fn k8v4_interleaved_attention_binding(
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    width: u64,
    rotary_pairs: u64,
    activation: seismic::Element,
    weight: seismic::Element,
    kv_dtype: seismic::DType,
) -> crate::AttentionBinding {
    use crate::planning::{AttentionForm, AttentionWidths, GateSpec, KeyValueSpec, ValueSpec};
    crate::AttentionBinding {
        shape: crate::AttentionShape {
            form: AttentionForm {
                gate: GateSpec::Interleaved,
                key_value: KeyValueSpec::Fresh {
                    key: weight,
                    value: ValueSpec::Projected(weight),
                },
                query_norm: false,
                key_norm: false,
                value_norm: false,
                sinks: false,
                rotary_adjacent: false,
                rotary_trailing: false,
                output_rotary: false,
                absorbed: None,
            },
            widths: AttentionWidths {
                hidden,
                kv_heads,
                group: heads / kv_heads.max(1),
                rotary_pairs,
                width,
                picks: 0,
            },
            key_rounding: crate::RoundingArgs::NONE,
        },
        key_value_only: false,
        norm: weight,
        query: weight,
        low_rank_query: None,
        output: weight,
        activation,
        history: magnitude_state::KvCodec::AffineK8V4.spec(kv_dtype, width as usize, width as usize),
        tail: crate::SublayerTail::Residual,
        selection: None,
        grouped: None,
        picked: None,
    }
}

pub use crate::planning::NGramRowRule;

pub use bind::{
    VERIFY_MAX_ROWS, DomainTablePack, ReadoutSelection, RecurrentBankStep, RowClass,
    StepLaunchMetadata, StepPlanKey, TokenInput,
};
pub use builder::{
    UnsupportedModel, IDENTITY_SHAPING, ROUTED_TILE_ROWS, AdmittedSelectionPlan,
    BlockStageNodes, StepBuildError, FfnStageNodes, MixerStageNodes, ModelSupport,
    ParallelFfnStageNodes, PerLayerStageNodes, ScratchSlots, SelectionMode,
    StateSpaceStageNodes, StepGraphLayout, build_target_step_graph,
    build_target_step_graph_for_selection, routed_group_max_blocks, supports_decoder,
    supports_target_plan, shaping_is_active, shaping_is_certifiable,
};
pub use state::{
    BlockNGramSlots, BlockRecurrentSlots, BlockWeightIndex, BufferBinding,
    EmbeddingTable, HistoryPlaneBinding, IndexerPlaneViews, KvHistoryBinding,
    PendingPlanes, PickedPlanes, SelectionPlanes,
    NGramArenaViews, NGramBuffers, OutputWeights, RecurrentArenaBinding, RotaryBuffers,
    StateBindings, TargetWeights, WeightBinding, block_ngram_slots, block_recurrent_slots,
};

use bind::{
    BoundStepTemplate, ElidedScratchSet, RowDispatchMode,
    StepOutputPool, StepScratchBuffers, StepUploadView, build_target_region_specs,
};
use builder::build_target_step_graph_with_specs;
use state::{CachedState, KvPlaneIndex, StateBackingIdentity};

// ---------------------------------------------------------------------------
// Submission and retirement
// ---------------------------------------------------------------------------

struct InFlightStep {
    step: Option<PinnedStepCompletion<CompiledRowPlan>>,
    stored_read_releases: StoredReadReleases,
    // Retire uploaded vision data with the consuming step. A cached row
    // class may never see another overlay of this shape.
    _conditioning: Vec<(seismic::Tensor, seismic::Tensor)>,
    ring_guard: Option<bind::StepRingGuard>,
    #[cfg(test)]
    inject_gpu_wait_err: bool,
}

impl InFlightStep {
    fn drain(&mut self) -> Result<(), DeviceError> {
        let gpu_outcome = {
            #[cfg(test)]
            let injected = if self.inject_gpu_wait_err {
                self.inject_gpu_wait_err = false;
                Some(Err(DeviceError::Lost(
                    "injected step wait failure".to_owned(),
                )))
            } else {
                None
            };
            #[cfg(not(test))]
            let injected: Option<Result<(), DeviceError>> = None;
            if let Some(res) = injected {
                let _ = self.step.take();
                res
            } else {
                match self.step.take() {
                    Some(step) => step
                        .wait()
                        .map(|_| ())
                        .map_err(crate::completion::step_error),
                    None => Ok(()),
                }
            }
        };
        let outcome = LandingOutcome::for_step(&gpu_outcome);
        let result = match self.ring_guard.take() {
            Some(guard) => guard.finish(gpu_outcome),
            None => gpu_outcome,
        };
        let tables = self.stored_read_releases.retire(outcome != LandingOutcome::Unfenced);
        crate::completion::join_retirement(result, tables)
    }

    fn wait(mut self) -> Result<(), DeviceError> {
        self.drain()
    }
}

impl Drop for InFlightStep {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

/// Failure points for the rank lifecycle tests. A refusal runs at the
/// actual ownership boundary, so peers exercise their usual recovery path.
#[derive(Clone, Copy)]
pub(crate) enum RankFault {
    RefuseLaunch,
    LoseCompletion,
    AfterStoredReads,
    AfterOutputLease,
}

/// Host inputs carried from a mesh advance to its rank worker.
#[derive(Default)]
pub(crate) struct RankInputs {
    pub(crate) fault: Option<(usize, RankFault)>,
    pub(crate) preceding: Vec<Option<u64>>,
    pub(crate) overlays: OwnedOverlays,
    pub(crate) router_probe: Option<crate::mesh::RouterProbeConfig>,
}

/// Stage media once per mesh launch and share it among all rank workers.
/// Text-only launches have no allocation or reference-count traffic.
#[derive(Clone, Default)]
pub(crate) struct OwnedOverlays(Option<Arc<[HostOverlay]>>);

pub(crate) struct HostOverlay {
    pub(crate) rows: std::ops::Range<usize>,
    bytes: Box<[u8]>,
}

impl OwnedOverlays {
    pub(crate) fn from_host(spans: Option<&[crate::mesh::ConditioningOverlay<'_>]>) -> Self {
        Self(spans.filter(|s| !s.is_empty()).map(|spans| {
            spans.iter().map(|span| HostOverlay {
                rows: span.row_start..span.row_end,
                bytes: span.f32_bytes.into(),
            }).collect()
        }))
    }

    pub(crate) fn slices(&self) -> &[HostOverlay] {
        self.0.as_deref().unwrap_or_default()
    }
}

#[derive(Clone, Copy)]
pub(crate) enum StepSource<'a> {
    Batch(&'a TargetLaunchCore),
    Rank(&'a RankInputs),
    Direct,
}

impl StepSource<'_> {
    fn overlay_count(self) -> usize {
        match self {
            Self::Direct => 0,
            Self::Rank(inputs) => inputs.overlays.slices().len(),
            Self::Batch(core) => match core.tokens() {
                crate::TargetTokens::Selected { .. } => 0,
                crate::TargetTokens::Host(slots) => slots.iter().map(|slot| {
                    slot.conditioning_slices.len()
                        + slot.conditioning.as_ref().map_or(0, |c| c.allocation().ranges().len())
                }).sum(),
            },
        }
    }

    /// Populate `[M] i32` media mask (`1` on conditioning/media overlay rows,
    /// `0` elsewhere). Single owner across `P=1` (`Batch`), `P>=2` (`Rank`),
    /// and direct launches.
    pub(super) fn fill_media_mask(self, mask: &mut [i32]) {
        mask.fill(0);
        match self {
            Self::Direct => {}
            Self::Rank(inputs) => {
                for span in inputs.overlays.slices() {
                    let start = span.rows.start.min(mask.len());
                    let end = span.rows.end.min(mask.len());
                    mask[start..end].fill(1);
                }
            }
            Self::Batch(core) => {
                if let crate::TargetTokens::Host(slots) = core.tokens() {
                    for (batch, slot) in core.batch().slots().zip(slots) {
                        let base = batch.span().start;
                        if let Some(lease) = &slot.conditioning {
                            for range in lease.allocation().ranges() {
                                let start = (base + range.destination.start).min(mask.len());
                                let end = (base + range.destination.end).min(mask.len());
                                mask[start..end].fill(1);
                            }
                        }
                        for slice in &slot.conditioning_slices {
                            let start = (base + slice.destination).min(mask.len());
                            let end = (base + slice.destination + slice.source.count).min(mask.len());
                            mask[start..end].fill(1);
                        }
                    }
                }
            }
        }
    }
}

/// RAII guard for [`StoredTable::queue`] reads issued for a step before its
/// GPU submission succeeds. If dropped before [`Self::into_submitted`], every
/// queued step is abandoned so the table's read timeline never wedges.
struct QueuedStoredReads {
    reads: Vec<(Arc<StoredTable>, StoredStep)>,
}

impl QueuedStoredReads {
    const GATE_TIMEOUT: Duration = Duration::from_secs(60);

    fn queue_and_wait(
        ngram_tables: &[Option<NGramBuffers>],
        source: StepSource<'_>,
        uploaded_tokens: &[u32],
        uploaded_media_mask: Option<&[i32]>,
    ) -> Result<Self, SubmitError> {
        let mut guard = Self { reads: Vec::new() };
        for ng_bufs in ngram_tables.iter().flatten() {
            let Some(table) = &ng_bufs.stored else {
                continue;
            };
            let blocking =
                ng_bufs.hash.media == magnitude_family_contracts::NGramMedia::Blocking;
            let rows = |preceding: &[Option<u64>], tokens: &[u32], media: Option<&[i32]>| {
                let slot_tokens: Vec<Option<u64>> = tokens
                    .iter()
                    .enumerate()
                    .filter(|(_, &tok)| tok != u32::MAX)
                    .map(|(i, &tok)| {
                        let is_media =
                            blocking && media.is_some_and(|m| m.get(i).copied().unwrap_or(0) != 0);
                        (!is_media).then_some(u64::from(tok))
                    })
                    .collect();
                if slot_tokens.is_empty() {
                    Vec::new()
                } else {
                    ng_bufs.hash.rows_with_media(preceding, &slot_tokens)
                }
            };
            let rows_per_slot = match source {
                StepSource::Batch(core) => core
                    .batch()
                    .slots()
                    .zip(core.slots())
                    .map(|(batch, slot)| {
                        let span = batch.span();
                        rows(
                            &slot.preceding,
                            &uploaded_tokens[span.clone()],
                            uploaded_media_mask.map(|m| &m[span]),
                        )
                    })
                    .collect(),
                StepSource::Rank(inputs) => {
                    vec![rows(&inputs.preceding, uploaded_tokens, uploaded_media_mask)]
                }
                // Raw packed-metadata callers own their table reads. Only
                // a target launch or mesh transaction owns a slot prefix.
                StepSource::Direct => continue,
            };
            let step = table.queue(StepRows::Known(rows_per_slot)).map_err(|e| {
                SubmitError::Device(DeviceError::Execution(format!(
                    "stored table queue failed: {e}"
                )))
            })?;
            guard.reads.push((Arc::clone(table), step));
        }
        guard.check_gates(matches!(source, StepSource::Rank(_)))?;
        Ok(guard)
    }

    fn check_gates(&self, mesh: bool) -> Result<(), SubmitError> {
        for (table, step) in &self.reads {
            let opened = step
                .gate
                .wait_signalled(step.value, Self::GATE_TIMEOUT)
                .map_err(|e| {
                    SubmitError::Device(DeviceError::Execution(format!(
                        "stored table gate wait failed: {e}"
                    )))
                })?;
            if !opened {
                return Err(SubmitError::Device(DeviceError::Execution(
                    "stored table gate timed out".into(),
                )));
            }
            // A mesh step owns one slot and has no later batch completion
            // to classify per-slot failures. Its gate settles every read.
            if mesh {
                let failure = table.failure(step.value);
                table.retire(step.value);
                if let Some(failure) = failure {
                    return Err(SubmitError::Device(DeviceError::Execution(failure.error)));
                }
            }
        }
        Ok(())
    }

    fn into_submitted(mut self) -> (Vec<StoredRead>, StoredReadReleases) {
        let reads = self.reads.iter()
            .map(|(table, step)| StoredRead::new(Arc::clone(table), step.value))
            .collect();
        (reads, StoredReadReleases(std::mem::take(&mut self.reads)))
    }
}

/// Once any device work has issued, the table must remain live until
/// retirement. An unfenced reader cannot safely return its rows for reuse.
struct StoredReadReleases(Vec<(Arc<StoredTable>, StoredStep)>);

impl StoredReadReleases {
    fn retire(&mut self, fenced: bool) -> Result<(), DeviceError> {
        let mut result = Ok(());
        for (table, step) in self.0.drain(..) {
            if !fenced {
                table.abort("stored table reader did not retire");
            } else if let Err(error) = step.read.reach(step.value) {
                let message = format!("stored table read release failed: {error}");
                table.abort(&message);
                result = crate::completion::join_retirement(result, Err(DeviceError::Execution(message)));
            }
        }
        result
    }
}

impl Drop for StoredReadReleases {
    fn drop(&mut self) {
        let _ = self.retire(false);
    }
}

impl Drop for QueuedStoredReads {
    fn drop(&mut self) {
        for (table, step) in self.reads.drain(..) {
            if let Err(err) = table.abandon(step.value) {
                table.abort(format!("pre-submit abandon failed: {err}"));
            }
        }
    }
}

/// The submission retains a host pin until retirement is observed. Dropping
/// the completion waits for device and service work before releasing the pin.
pub struct StepCompletion {
    device: DeviceCompletion,
    generation_id: GenerationId,
    pin: Option<GenerationPin<CompiledRowPlan>>,
}

impl StepCompletion {
    fn submit(
        waiter: &CompletionWaiter,
        step: PinnedStepCompletion<CompiledRowPlan>,
        stored_read_releases: StoredReadReleases,
        conditioning: Vec<(seismic::Tensor, seismic::Tensor)>,
        ring_guard: bind::StepRingGuard,
    ) -> Self {
        let generation_id = step.generation_id();
        let pin = step.pin().clone_pin();
        let in_flight = InFlightStep {
            step: Some(step),
            stored_read_releases,
            _conditioning: conditioning,
            ring_guard: Some(ring_guard),
            #[cfg(test)]
            inject_gpu_wait_err: false,
        };
        Self {
            device: waiter.wait_for(move || in_flight.wait()),
            generation_id,
            pin: Some(pin),
        }
    }

    pub fn generation_id(&self) -> GenerationId {
        self.generation_id
    }
}

impl Completion for StepCompletion {
    fn is_complete(&self) -> bool {
        self.device.is_complete()
    }

    fn result(&mut self) -> Result<(), DeviceError> {
        let _wait = seismic::host_trace::phase(seismic::host_trace::Phase::SyncWait);
        let result = self.device.result();
        self.pin = None;
        result
    }

    fn notify(&mut self, wake: CompletionWake) {
        self.device.notify(wake);
    }
}

/// Non-blocking submission returned by [`DecoderProgram::submit`].
///
/// Field drop order is load-bearing: `completion` drops first so the device
/// step completes and releases its [`seismic::kernel::ExecutionHazardPin`]s,
/// [`seismic::kernel::VramReservation`], and [`GenerationPin`] before
/// `workspace`, `output`, and any pinned `_device_selected_tokens` drop.
pub struct TargetSubmission {
    completion: StepCompletion,
    launch: TargetLaunchCore,
    workspace: TargetLaunchWorkspace,
    output: TargetOutput,
    _device_selected_tokens: Option<GraphOutputTensor>,
}

impl TargetSubmission {
    /// Executable [`GenerationId`] pinned by this in-flight submission.
    #[inline]
    pub fn generation_id(&self) -> GenerationId {
        self.completion.generation_id()
    }
}

impl SubmittedTarget for TargetSubmission {
    fn launch(&self) -> &TargetLaunchCore {
        &self.launch
    }

    fn output(&self) -> &TargetOutput {
        &self.output
    }
}

impl ProgramSubmission for TargetSubmission {
    type CompletedWork = CompletedTargetWork;

    fn completion(&mut self) -> &mut dyn Completion {
        &mut self.completion
    }

    fn finish(mut self) -> Result<Self::CompletedWork, DeviceError> {
        self.completion.result()?;
        drop(self.workspace);
        drop(self._device_selected_tokens);
        Ok(CompletedWork::new(self.launch, self.output))
    }
}

// ---------------------------------------------------------------------------
// Full-model decoder
// ---------------------------------------------------------------------------

/// Construction or precompilation error for [`DecoderProgram`].
#[derive(Clone, Debug)]
pub enum TargetProgramError {
    Unsupported(UnsupportedModel),
    Weights(String),
    Rotary(String),
    Build(StepBuildError),
    Waiter(String),
}

impl fmt::Display for TargetProgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(e) => write!(f, "{e}"),
            Self::Weights(e) => write!(f, "target weight binding failed: {e}"),
            Self::Rotary(e) => write!(f, "target rotary table build failed: {e}"),
            Self::Build(e) => write!(f, "target graph build failed: {e}"),
            Self::Waiter(e) => write!(f, "target completion waiter failed: {e}"),
        }
    }
}

impl std::error::Error for TargetProgramError {}

impl From<UnsupportedModel> for TargetProgramError {
    fn from(e: UnsupportedModel) -> Self {
        Self::Unsupported(e)
    }
}

impl From<StepBuildError> for TargetProgramError {
    fn from(e: StepBuildError) -> Self {
        Self::Build(e)
    }
}

/// A ranked search consumes the exact visits. A canonical measurement
/// binds all physical dimensions but takes no price or split specialization
/// from the values inside the current span tables.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum HistoryInput {
    Observed(BTreeMap<usize, seismic::measure::pricing::ObservedHistory>),
    Runtime,
}

/// Observed per-segment recurrent scan visits by block, strictly distinct by
/// type from attention KV depths ([`HistoryInput`]).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ScanVisitsInput {
    Observed(BTreeMap<usize, seismic::measure::pricing::RecurrentScanVisits>),
    Runtime,
}

/// Extract ordered per-segment step counts AND exact 3-scan
/// `(replay, prefix, suffix)` per-slot visit profiles for `gated_delta`,
/// `kimi_delta`, and `state_space` from a step's active recurrent upload table,
/// retaining zero-length rows and skew and failing closed on truncated or
/// invalid ranges.
fn recurrent_split_scan_visits(
    recurrent: &bind::RecurrentUploadView<'_>,
) -> Result<Option<seismic::measure::pricing::RecurrentScanVisits>, String> {
    match *recurrent {
        bind::RecurrentUploadView::Batch {
            actual_slots,
            segments,
            previous_tape,
            stop,
            ..
        } => {
            if actual_slots == 0 {
                return Ok(None);
            }
            let active_segments = segments.get(..actual_slots).ok_or_else(|| {
                format!(
                    "recurrent segments length {} is shorter than actual_slots={actual_slots}",
                    segments.len()
                )
            })?;
            let active_tape = previous_tape.get(..actual_slots).ok_or_else(|| {
                format!(
                    "recurrent previous_tape length {} is shorter than actual_slots={actual_slots}",
                    previous_tape.len()
                )
            })?;
            let active_stop = stop.get(..actual_slots).ok_or_else(|| {
                format!(
                    "recurrent stop length {} is shorter than actual_slots={actual_slots}",
                    stop.len()
                )
            })?;
            seismic::measure::pricing::RecurrentScanVisits::from_split_segments(
                active_segments,
                active_tape,
                active_stop,
            )
            .map(Some)
        }
        bind::RecurrentUploadView::Packed {
            slot_segments,
            banks,
        } => {
            if banks.is_empty() {
                return Ok(None);
            }
            let active_segments = slot_segments.get(..banks.len()).ok_or_else(|| {
                format!(
                    "recurrent slot_segments length {} is shorter than banks length {}",
                    slot_segments.len(),
                    banks.len()
                )
            })?;
            let prev_tape: Vec<i32> = banks.iter().map(|b| b.previous_tape).collect();
            let stop: Vec<i32> = banks.iter().map(|b| b.stop).collect();
            seismic::measure::pricing::RecurrentScanVisits::from_split_segments(
                active_segments,
                &prev_tape,
                &stop,
            )
            .map(Some)
        }
    }
}

/// Extract ordered per-segment step counts for `short_conv_rows` from a step's
/// active recurrent upload table, retaining zero-length rows and skew and
/// failing closed on truncated or invalid ranges.
fn short_conv_scan_visits(
    recurrent: &bind::RecurrentUploadView<'_>,
) -> Result<Option<seismic::measure::pricing::RecurrentScanVisits>, String> {
    let active: &[[i32; 2]] = match *recurrent {
        bind::RecurrentUploadView::Batch {
            actual_slots,
            segments,
            ..
        } => {
            if actual_slots == 0 {
                return Ok(None);
            }
            segments.get(..actual_slots).ok_or_else(|| {
                format!(
                    "recurrent segments length {} is shorter than actual_slots={actual_slots}",
                    segments.len()
                )
            })?
        }
        bind::RecurrentUploadView::Packed {
            slot_segments,
            banks,
        } => {
            if banks.is_empty() {
                return Ok(None);
            }
            slot_segments.get(..banks.len()).ok_or_else(|| {
                format!(
                    "recurrent slot_segments length {} is shorter than banks length {}",
                    slot_segments.len(),
                    banks.len()
                )
            })?
        }
    };
    seismic::measure::pricing::RecurrentScanVisits::from_segment_ranges(active).map(Some)
}

/// Physical extents for one admitted invocation. A warm contract has no
/// invocation. Its row class describes capacity only.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct TargetWorkload {
    experts: Option<Arc<bind::workload::ExpertShapes>>,
    state: Option<Arc<bind::workload::StateShapes>>,
    pub dispatch_rows: usize,
    pub out_rows: usize,
    pub feature_rows: usize,
    pub select_rows: usize,
    pub mask_count: usize,
    pub has_mask: bool,
    pub overlay_rows: Vec<usize>,
    pub recurrent_slots: usize,
    pub visible_segments: Vec<usize>,
    /// Observed attention KV traversal by block, before assigning node IDs.
    history: HistoryInput,
    /// Observed per-segment recurrent scan visits by block, before assigning node IDs.
    scan_visits: ScanVisitsInput,
}

impl TargetWorkload {
    /// History and scan lengths can change the winner, but the same winner can
    /// retain its templates only if all non-value binding guards agree.
    fn same_binding(&self, other: &Self) -> bool {
        let Self {
            experts,
            state,
            dispatch_rows,
            out_rows,
            feature_rows,
            select_rows,
            mask_count,
            has_mask,
            overlay_rows,
            recurrent_slots,
            visible_segments,
            history,
            scan_visits,
        } = self;
        std::mem::discriminant(history) == std::mem::discriminant(&other.history)
            && std::mem::discriminant(scan_visits) == std::mem::discriminant(&other.scan_visits)
            && experts == &other.experts
            && state == &other.state
            && *dispatch_rows == other.dispatch_rows
            && *out_rows == other.out_rows
            && *feature_rows == other.feature_rows
            && *select_rows == other.select_rows
            && *mask_count == other.mask_count
            && *has_mask == other.has_mask
            && overlay_rows == &other.overlay_rows
            && *recurrent_slots == other.recurrent_slots
            && visible_segments == &other.visible_segments
    }

    fn parameterize_history(&mut self) {
        // No prior observation survives in the key or the formed plan.
        // The table dimensions, state views and every other binding guard
        // stay in this workload and still partition generations.
        self.history = HistoryInput::Runtime;
        self.scan_visits = ScanVisitsInput::Runtime;
    }

    fn observe(
        input: &StepUploadView<'_>,
        selection: AdmittedSelectionPlan,
        source: StepSource<'_>,
        plan: &TargetProgramPlan,
        experts: Option<Arc<bind::workload::ExpertShapes>>,
        state: Option<Arc<bind::workload::StateShapes>>,
        mode: RowDispatchMode,
    ) -> Result<Self, String> {
        let dispatch_rows = bind::resolve_dispatch_rows(
            input.plan_key.row_class, input.actual_rows, mode,
        )?;
        let mut visible_segments = Vec::with_capacity(input.history_domains.len());
        let mut traversal = Vec::with_capacity(input.history_domains.len());
        for domain in 0..input.history_domains.len() {
            let (segments, length) = input.history_domains.geometry(
                domain, dispatch_rows, input.row_class.segments(),
            )?;
            visible_segments.push(segments);
            traversal.push(length);
        }
        let mut history_tokens = BTreeMap::new();
        if let Some(state) = &state {
            for (block, op) in plan.blocks().iter().enumerate() {
                let crate::MixerProgramSlot::Attention(attention) = op.mixer() else { continue };
                // A selection bitmap can discard arbitrary keys.
                if attention.selection.is_some() || attention.picked.is_some() { continue; }
                let domain = state.domain(block)
                    .ok_or_else(|| format!("missing key history for block {block}"))?;
                let primary = traversal.get(domain)
                    .ok_or_else(|| format!("missing history domain {domain} for block {block}"))?;
                history_tokens.insert(block, seismic::measure::pricing::ObservedHistory {
                    primary: primary.clone(),
                    picked: None,
                });
            }
        }
        let mut scan_visits = BTreeMap::new();
        let has_recurrent_scan_block = plan.blocks().iter().any(|op| {
            matches!(
                op.mixer(),
                crate::MixerProgramSlot::Recurrent(_) | crate::MixerProgramSlot::StateSpace(_)
            )
        });
        if has_recurrent_scan_block {
            if let Some(visits) = recurrent_split_scan_visits(&input.recurrent)? {
                for (block, op) in plan.blocks().iter().enumerate() {
                    if matches!(
                        op.mixer(),
                        crate::MixerProgramSlot::Recurrent(_)
                            | crate::MixerProgramSlot::StateSpace(_)
                    ) {
                        scan_visits.insert(block, visits.clone());
                    }
                }
            }
        }
        let has_short_conv_block = plan
            .blocks()
            .iter()
            .any(|op| matches!(op.mixer(), crate::MixerProgramSlot::ShortConv(_)));
        if has_short_conv_block {
            if let Some(visits) = short_conv_scan_visits(&input.recurrent)? {
                for (block, op) in plan.blocks().iter().enumerate() {
                    if matches!(op.mixer(), crate::MixerProgramSlot::ShortConv(_)) {
                        scan_visits.insert(block, visits.clone());
                    }
                }
            }
        }
        let mut overlay_rows = Vec::with_capacity(source.overlay_count());
        match source {
            StepSource::Direct => {}
            StepSource::Rank(rank) => overlay_rows.extend(rank.overlays.slices().iter().map(|s| s.rows.len())),
            StepSource::Batch(core) => {
                if let crate::TargetTokens::Host(slots) = core.tokens() {
                    for slot in slots {
                        if let Some(lease) = &slot.conditioning {
                            overlay_rows.extend(lease.allocation().ranges().iter().map(|r| r.destination.len()));
                        }
                        overlay_rows.extend(slot.conditioning_slices.iter().map(|s| s.source.count));
                    }
                }
            }
        }
        Ok(Self {
            experts,
            state,
            dispatch_rows,
            out_rows: selection.out_rows_count,
            feature_rows: selection.feature_rows_count,
            select_rows: selection.select_rows_count,
            mask_count: input.mask_count,
            has_mask: selection.has_mask,
            overlay_rows,
            recurrent_slots: input.recurrent.slots(),
            visible_segments,
            history: HistoryInput::Observed(history_tokens),
            scan_visits: ScanVisitsInput::Observed(scan_visits),
        })
    }

}

impl StepGraphLayout {
    /// The valuation and the live binder agree on block identity even if
    /// node IDs are sparse or the source order changes between regimes.
    pub(crate) fn observed_history(
        &self,
        graph: &seismic::kernel::ComposedStepGraph,
        mut traversal: impl FnMut(usize) -> Option<seismic::measure::pricing::ObservedHistory>,
    ) -> BTreeMap<usize, seismic::measure::pricing::ObservedHistory> {
        let mut lengths = HashMap::new();
        for block in &self.blocks {
            if let Some(id) = block.mixer.history_node() {
                if let Some(tokens) = traversal(block.block_index) {
                    assert!(lengths.insert(id, tokens).is_none());
                }
            }
        }
        if lengths.is_empty() {
            return BTreeMap::new();
        }
        let observed = graph.nodes().iter().enumerate()
            .filter_map(|(i, node)| lengths.remove(&node.id).map(|v| (i, v)))
            .collect();
        assert!(lengths.is_empty(), "history reader belongs to the step");
        observed
    }

    /// Map per-block ragged recurrent [`RecurrentScanVisits`](seismic::measure::pricing::RecurrentScanVisits)
    /// onto their original step-node positions in `graph`, parallel to
    /// [`Self::observed_history`] and strictly type-distinct from attention KV depths.
    pub(crate) fn observed_scan_visits(
        &self,
        graph: &seismic::kernel::ComposedStepGraph,
        mut visits_for_block: impl FnMut(usize) -> Option<seismic::measure::pricing::RecurrentScanVisits>,
    ) -> BTreeMap<usize, seismic::measure::pricing::RecurrentScanVisits> {
        let mut by_node = HashMap::new();
        for block in &self.blocks {
            let scan_node = match block.mixer {
                MixerStageNodes::Recurrent(n) => Some(n.step),
                MixerStageNodes::StateSpace(n) => Some(n.step),
                MixerStageNodes::ShortConv(n) => Some(n.conv),
                _ => None,
            };
            if let Some(id) = scan_node {
                if let Some(visits) = visits_for_block(block.block_index) {
                    assert!(by_node.insert(id, visits).is_none());
                }
            }
        }
        if by_node.is_empty() {
            return BTreeMap::new();
        }
        let observed = graph
            .nodes()
            .iter()
            .enumerate()
            .filter_map(|(i, node)| by_node.remove(&node.id).map(|v| (i, v)))
            .collect();
        assert!(by_node.is_empty(), "recurrent scan node belongs to the step");
        observed
    }
}

/// Structural shape of a single-row (`M = 1`) observed attention traversal
/// certified inside a [`HistoryReuseWindow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeTraversalKind {
    Uniform,
    Segmented {
        cached_spans: usize,
        fresh_tokens: u32,
        nested: bool,
    },
}

/// Per-attention-block certified inclusive KV token range `[lo, hi]`
/// within which the registered Decode generation has been verified to remain
/// both feasible and optimal under the active objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlockHistoryWindow {
    kind: DecodeTraversalKind,
    lo: u32,
    hi: u32,
}

impl BlockHistoryWindow {
    fn from_traversal(primary: &seismic::measure::pricing::HistoryTraversal) -> Option<Self> {
        use seismic::measure::pricing::HistoryTraversal;
        match primary {
            HistoryTraversal::Uniform(n) => Some(Self {
                kind: DecodeTraversalKind::Uniform,
                lo: *n,
                hi: *n,
            }),
            HistoryTraversal::Segmented {
                cached,
                fresh,
                nested,
            } if cached.len() == 1 && fresh.len() == 1 => {
                let total = primary.at(0, 1)?;
                Some(Self {
                    kind: DecodeTraversalKind::Segmented {
                        cached_spans: cached[0].len(),
                        fresh_tokens: fresh[0],
                        nested: *nested,
                    },
                    lo: total,
                    hi: total,
                })
            }
            _ => None,
        }
    }

    fn from_observed(history: &seismic::measure::pricing::ObservedHistory) -> Option<Self> {
        if history.picked.is_some() {
            return None;
        }
        Self::from_traversal(&history.primary)
    }

    fn contains_traversal(&self, primary: &seismic::measure::pricing::HistoryTraversal) -> bool {
        let Some(incoming) = Self::from_traversal(primary) else {
            return false;
        };
        // Non-emptiness (`T == 0` vs `T >= 1`) is a hard feasibility boundary
        // (`all_rows_nonempty` / `requires_nonempty_ok`) and must never be crossed.
        incoming.kind == self.kind
            && (incoming.lo >= 1) == (self.lo >= 1)
            && incoming.lo >= self.lo
            && incoming.lo <= self.hi
    }

    fn contains(&self, history: &seismic::measure::pricing::ObservedHistory) -> bool {
        history.picked.is_none() && self.contains_traversal(&history.primary)
    }
}

/// Certified KV-depth reuse window for one registered `RowClass::Decode`
/// generation, preventing redundant per-token 32-layer global compiler search
/// while preserving feasibility, decision optimality, and fresh per-step
/// execution state.
#[derive(Clone, Debug)]
struct HistoryReuseWindow {
    anchor_key: CompiledPlanKey,
    family: FamilyId,
    certified_generation: GenerationId,
    bounds: BTreeMap<usize, BlockHistoryWindow>,
    /// Pre-resolved `(domain_idx, bound)` list for O(domains) zero-allocation
    /// decode window matching before constructing `CompiledPlanKey`.
    domain_bounds: Vec<(usize, BlockHistoryWindow)>,
    has_recurrent_scan_block: bool,
    expected_recurrent_visits: Option<seismic::measure::pricing::RecurrentScanVisits>,
    has_short_conv_block: bool,
    expected_short_conv_visits: Option<seismic::measure::pricing::RecurrentScanVisits>,
    fast_match_eligible: bool,
    certified_span: u32,
}

impl HistoryReuseWindow {
    fn matches(&self, key: &CompiledPlanKey) -> bool {
        if !key.row_class().is_decode() || !self.anchor_key.same_variant(key) {
            return false;
        }
        let (Some(anchor_w), Some(incoming_w)) = (&self.anchor_key.workload, &key.workload) else {
            return false;
        };
        if incoming_w.dispatch_rows != 1
            || !anchor_w.same_binding(incoming_w)
            || anchor_w.scan_visits != incoming_w.scan_visits
        {
            return false;
        }
        let HistoryInput::Observed(incoming_hist) = &incoming_w.history else {
            return false;
        };
        if incoming_hist.len() != self.bounds.len() || incoming_hist.is_empty() {
            return false;
        }
        self.bounds.iter().all(|(block, window)| {
            incoming_hist
                .get(block)
                .is_some_and(|obs| window.contains(obs))
        })
    }

    fn is_forward_continuation(&self, key: &CompiledPlanKey) -> bool {
        let Some(HistoryInput::Observed(incoming_hist)) =
            key.workload.as_ref().map(|w| &w.history)
        else {
            return false;
        };
        if incoming_hist.len() != self.bounds.len() || incoming_hist.is_empty() {
            return false;
        }
        let mut any_advanced = false;
        for (block, window) in &self.bounds {
            let Some(incoming) = incoming_hist
                .get(block)
                .and_then(BlockHistoryWindow::from_observed)
            else {
                return false;
            };
            if incoming.kind != window.kind
                || (incoming.lo >= 1) != (window.lo >= 1)
                || incoming.lo < window.lo
            {
                return false;
            }
            if incoming.lo > window.hi {
                any_advanced = true;
            }
        }
        any_advanced
    }
}

fn block_history_cap(geometry: &Decoder, block_index: usize) -> u32 {
    use magnitude_family_contracts::{HistoryDomain, HistoryRows, Operator};
    let limit = geometry.context_limit;
    let Some(block) = geometry.blocks.get(block_index) else {
        return u32::try_from(limit).unwrap_or(u32::MAX);
    };
    fn resolve_domain<'a>(
        geometry: &'a Decoder,
        mut rows: &'a magnitude_family_contracts::HistoryRows,
    ) -> Option<magnitude_family_contracts::HistoryDomain> {
        use magnitude_family_contracts::{HistoryRows, Operator};
        for _ in 0..8 {
            match rows {
                HistoryRows::Own(producer) => return Some(producer.domain()),
                HistoryRows::Shared { source, part } => {
                    let src_sublayer = geometry
                        .blocks
                        .get(source.block as usize)?
                        .sublayers
                        .get(source.sublayer as usize)?;
                    let Operator::Attention(attn) = &src_sublayer.op else {
                        return None;
                    };
                    rows = &attn.history.get(*part as usize)?.rows;
                }
            }
        }
        None
    }
    for sublayer in &block.sublayers {
        if let Operator::Attention(attn) = &sublayer.op {
            let cap = match attn
                .history
                .first()
                .and_then(|src| resolve_domain(geometry, &src.rows))
            {
                Some(HistoryDomain::Window { tokens }) => tokens.min(limit),
                Some(HistoryDomain::Block { rate }) => limit.div_ceil(rate.max(1)),
                Some(HistoryDomain::Token) | None => limit,
            };
            return u32::try_from(cap).unwrap_or(u32::MAX);
        }
    }
    u32::try_from(limit).unwrap_or(u32::MAX)
}

fn shift_observed_history(
    history: &seismic::measure::pricing::ObservedHistory,
    delta: u32,
) -> Option<seismic::measure::pricing::ObservedHistory> {
    use seismic::measure::pricing::{HistoryTraversal, ObservedHistory};
    if history.picked.is_some() {
        return None;
    }
    if delta == 0 {
        return Some(history.clone());
    }
    match &history.primary {
        HistoryTraversal::Uniform(n) => Some(ObservedHistory {
            primary: HistoryTraversal::Uniform(n.checked_add(delta)?),
            picked: None,
        }),
        HistoryTraversal::Segmented {
            cached,
            fresh,
            nested,
        } if cached.len() == 1 && fresh.len() == 1 && !cached[0].is_empty() => {
            let mut row = cached[0].to_vec();
            row[0] = row[0].checked_add(delta)?;
            let shifted = HistoryTraversal::Segmented {
                cached: Arc::from([Arc::<[u32]>::from(row)]),
                fresh: Arc::clone(fresh),
                nested: *nested,
            };
            shifted.at(0, 1)?;
            Some(ObservedHistory {
                primary: shifted,
                picked: None,
            })
        }
        _ => None,
    }
}

const INITIAL_HISTORY_WINDOW_SPAN: u32 = 64;
const MAX_HISTORY_WINDOW_SPAN: u32 = 1024;
const MIN_HISTORY_WINDOW_PROBE: u32 = 4;
const MAX_HISTORY_WINDOW_HALVINGS: usize = 4;

/// Internal cache key pairing `(row_class, demand)` with the admitted
/// [`SelectionMode`] and active [`PrecisionContract`] so stale precision
/// plans can never be looked up or reused.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CompiledPlanKey {
    workload: Option<TargetWorkload>,
    step_key: StepPlanKey,
    selection_mode: SelectionMode,
    has_mask: bool,
    overlays: usize,
    router_probes: Vec<builder::RouterProbePlan>,
    precision: PrecisionContract,
}

impl CompiledPlanKey {
    #[cfg(test)]
    pub(crate) fn demand(&self) -> Demand {
        self.step_key.demand()
    }

    fn dispatch_rows(&self) -> usize {
        self.workload.as_ref().map_or(self.row_class().rows(), |w| w.dispatch_rows)
    }

    fn same_variant(&self, other: &Self) -> bool {
        self.step_key == other.step_key && self.selection_mode == other.selection_mode
            && self.has_mask == other.has_mask && self.overlays == other.overlays
            && self.router_probes == other.router_probes && self.precision == other.precision
    }

    pub(crate) fn row_class(&self) -> RowClass {
        self.step_key.row_class
    }

    pub(crate) fn unmasked(
        target: &TargetProgramPlan,
        step_key: StepPlanKey,
        precision: &PrecisionContract,
    ) -> Self {
        Self {
            step_key,
            selection_mode: SelectionMode::default_for(target, step_key.row_class, step_key.demand()),
            has_mask: false,
            overlays: 0,
            workload: None,
            router_probes: Vec::new(),
            precision: precision.clone(),
        }
    }

    /// Ordinary selection and shaped, masked selection use different
    /// compositions. Include both in component diagnostics and inventory.
    pub(crate) fn shaped(mut self) -> Self {
        assert!(self.step_key.demand().contains(Demand::SELECT));
        self.selection_mode = SelectionMode::Shaped;
        self.has_mask = true;
        self
    }

    pub(crate) fn admitted_qualification(
        input: &StepUploadView<'_>,
        selection: AdmittedSelectionPlan,
        precision: &PrecisionContract,
    ) -> Self {
        Self {
            step_key: input.plan_key,
            selection_mode: selection.mode,
            has_mask: selection.has_mask,
            overlays: 0,
            workload: None,
            router_probes: Vec::new(),
            precision: precision.clone(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admitted_observed(
        input: &StepUploadView<'_>,
        selection: AdmittedSelectionPlan,
        source: StepSource<'_>,
        geometry: &Decoder,
        plan: &TargetProgramPlan,
        experts: Option<Arc<bind::workload::ExpertShapes>>,
        state: Option<StepStateSource<'_>>,
        mode: RowDispatchMode,
        precision: &PrecisionContract,
        parameterize_history: bool,
    ) -> Result<Self, String> {
        let state_shapes = match state {
            Some(StepStateSource::Cached(cached)) => Some(Arc::clone(
                cached
                    .shapes
                    .get_or_init(|| {
                        bind::workload::StateShapes::observe(
                            StepStateSource::Cached(cached),
                            plan,
                            geometry,
                        )
                        .map(Arc::new)
                    })
                    .as_ref()
                    .map_err(Clone::clone)?,
            )),
            Some(StepStateSource::Direct(actual)) => Some(Arc::new(
                bind::workload::StateShapes::observe(
                    StepStateSource::Direct(actual),
                    plan,
                    geometry,
                )?,
            )),
            None => None,
        };
        Self::admitted_observed_with_shapes(
            input,
            selection,
            source,
            plan,
            experts,
            state_shapes,
            mode,
            precision,
            parameterize_history,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admitted_observed_with_shapes(
        input: &StepUploadView<'_>,
        selection: AdmittedSelectionPlan,
        source: StepSource<'_>,
        plan: &TargetProgramPlan,
        experts: Option<Arc<bind::workload::ExpertShapes>>,
        state_shapes: Option<Arc<bind::workload::StateShapes>>,
        mode: RowDispatchMode,
        precision: &PrecisionContract,
        parameterize_history: bool,
    ) -> Result<Self, String> {
        let mut workload = TargetWorkload::observe(
            input,
            selection,
            source,
            plan,
            experts,
            state_shapes,
            mode,
        )?;
        if parameterize_history {
            workload.parameterize_history();
        }
        Ok(Self {
            step_key: input.plan_key,
            selection_mode: selection.mode,
            has_mask: selection.has_mask,
            overlays: source.overlay_count(),
            workload: Some(workload),
            router_probes: Vec::new(),
            precision: precision.clone(),
        })
    }
}

/// Inputs shared by serving, cold-profile verification and saved case replay.
/// The opened device owns storage. A cold target profile can supply the
/// compilation capabilities without opening the target driver.
pub(crate) struct TargetStepSource<'a> {
    pub(crate) device: &'a Device,
    pub(crate) charges: &'a seismic::Charges,
    pub(crate) device_id: DeviceId,
    pub(crate) geometry: &'a Decoder,
    pub(crate) plan: &'a TargetProgramPlan,
    pub(crate) state_plan: Option<&'a StateResourcePlan>,
    pub(crate) weights: bind::RegionWeights<'a>,
    pub(crate) graph_captured: bool,
    pub(crate) source_overrides: Option<&'a HashMap<String, &'static str>>,
    pub(crate) search: ComposedSearchContext<'a>,
    pub(crate) rank_exchanges: Option<&'a RankExchanges>,
}

pub(crate) struct FormedTargetStep {
    pub(crate) layout: StepGraphLayout,
    pub(crate) fused_plan: FusedStepPlan,
    pub(crate) elided_scratch: ElidedScratchSet,
    pub(crate) plan: CompiledStepPlan,
}

/// A winner independently authorized for the current traversal. The
/// projection contains only the static DAG and resolved physical bindings.
struct SelectedTargetStep {
    projection: Arc<TargetStepInputs>,
    fused_plan: FusedStepPlan,
    elided_scratch: ElidedScratchSet,
}

struct CompiledTargetStep {
    projection: Arc<TargetStepInputs>,
    fused_plan: FusedStepPlan,
    elided_scratch: ElidedScratchSet,
    plan: CompiledStepPlan,
    code_digest: [u8; 32],
    state_producers: BTreeMap<StateRole, [u8; 32]>,
}

/// Rollback handle for a scratch slot provisionally borrowed from a prior idle
/// generation during `ensure_compiled_plan`. If publishing the replacement
/// generation fails, the exact [`ScratchSlotRuntime`] (and its original active
/// row count) is restored into the prior generation so no live backing is lost.
#[must_use = "recycled scratch must be committed via register_family or rolled back on failure"]
struct RecycledScratchRollback {
    source_family: FamilyId,
    slot_idx: usize,
    prior_rows: usize,
    template: Option<BoundStepTemplate>,
    last_in_flight: Option<Arc<SharedOutcome>>,
}

/// Selection-shaping inputs needed to resolve [`SelectionMode`] when checking
/// exact live prefill-slot coverage without duplicating selection admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillSelection {
    pub has_select_subset: bool,
    pub any_shapes: bool,
    pub all_certifiable: bool,
    pub out_rows_count: usize,
}

impl PrefillSelection {
    pub const fn unshaped() -> Self {
        Self {
            has_select_subset: false,
            any_shapes: false,
            all_certifiable: true,
            out_rows_count: 1,
        }
    }
}

/// Exact target prefill launch geometry required to prove that a live compiled
/// family already holds reusable prefill scratch (strictly separate from the
/// upper-bound sizing query [`DecoderProgram::prefill_arena_bytes_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LivePrefillShape {
    /// Target batch row count (rounded up to its sealed prefill row bucket).
    pub rows: u64,
    /// Target [`Demand`] bits.
    pub demand: Demand,
    /// Exact history-segment class (`RowClass::segments()`).
    pub segments: std::num::NonZeroUsize,
    /// Whether any selected row carries a vocabulary mask (`CompiledPlanKey::has_mask`).
    pub has_mask: bool,
    /// Number of conditioning/image overlay slices (`CompiledPlanKey::overlays`).
    pub overlays: usize,
    /// Selection-shaping summary when `demand.contains(Demand::SELECT)`.
    pub selection: PrefillSelection,
}

impl LivePrefillShape {
    /// Unmasked, zero-overlay, unshaped prefill launch geometry for `(rows, demand, segments)`.
    pub const fn plain(rows: u64, demand: Demand, segments: std::num::NonZeroUsize) -> Self {
        Self {
            rows,
            demand,
            segments,
            has_mask: false,
            overlays: 0,
            selection: PrefillSelection::unshaped(),
        }
    }
}

/// Query for exact live prefill-arena coverage
/// ([`DecoderProgram::live_prefill_arena_covers`]), kept strictly separate from
/// the upper-bound sizing query [`DecoderProgram::prefill_arena_bytes_for`].
///
/// Whenever the caller cannot prove the exact target segment/key geometry
/// (`Unproved`), reuse is treated as unproved (`false`) unless the batch needs
/// zero elastic prefill arena (`places == 0` or `rows <= VERIFY_ROWS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillCoverageQuery {
    /// Caller proved the exact target prefill launch geometry.
    Exact(LivePrefillShape),
    /// Caller cannot prove exact target key geometry (e.g. unknown segments or
    /// demand). Covered only when `arena == 0`.
    Unproved { rows: Option<u64> },
}

impl PrefillCoverageQuery {
    /// Construct an unmasked, zero-overlay, unshaped coverage query from
    /// optional `(rows, demand, segments)`. Any `None` (or `0` segments) yields
    /// [`Self::Unproved`].
    pub fn plain(
        rows: Option<u64>,
        demand: Option<Demand>,
        segments: Option<usize>,
    ) -> Self {
        match (rows, demand, segments.and_then(std::num::NonZeroUsize::new)) {
            (Some(rows), Some(demand), Some(segments)) => {
                Self::Exact(LivePrefillShape::plain(rows, demand, segments))
            }
            _ => Self::Unproved { rows },
        }
    }

    /// Known row count of the query, if any.
    pub const fn rows(self) -> Option<u64> {
        match self {
            Self::Exact(shape) => Some(shape.rows),
            Self::Unproved { rows } => rows,
        }
    }
}

impl SelectedTargetStep {
    fn matches_generation(&self, active: &CompiledRowPlan, exchanges: Option<&Arc<RankExchanges>>) -> bool {
        Arc::ptr_eq(&active.projection, &self.projection)
            && active.rank_exchanges.as_ref() == exchanges
            && active.elided_scratch == self.elided_scratch
            && active.fused_plan.same_execution(&self.fused_plan)
    }
}

/// The target graph and its entry specializations are identical during
/// header-only planning and device formation. Only the origin of the weight
/// metadata differs.
pub(crate) struct TargetStepInputs {
    pub graph: seismic::kernel::ComposedStepGraph,
    pub scratch: Vec<seismic::kernel::ScratchSlotSpec>,
    pub layout: StepGraphLayout,
    pub regions: bind::TargetRegionSpecs,
}

impl TargetStepInputs {
    pub(crate) const DEFAULT_CAPTURE: bool = true;

    pub(crate) fn build(
        device_id: DeviceId,
        geometry: &Decoder,
        plan: &TargetProgramPlan,
        weights: bind::RegionWeights<'_>,
        state: Option<&StateResourcePlan>,
        key: &CompiledPlanKey,
        captured: bool,
        diagnostics: Option<&mut crate::native::DiagnosticSpecs>,
    ) -> Result<Self, StepBuildError> {
        let step = key.step_key;
        let (graph, scratch, layout) = build_target_step_graph_with_specs(
            device_id, geometry, plan, state, step.row_class, step.demand(), key.selection_mode,
            key.overlays, &key.router_probes, captured,
        )?;
        let mut regions = build_target_region_specs(
            geometry, plan, weights, &layout, &key.precision, key.has_mask, graph.nodes().len(),
            diagnostics,
        )?;
        regions.filter_externally_used_scratch_slots(&graph);
        Ok(Self { graph, scratch, layout, regions })
    }
}

impl TargetStepSource<'_> {
    pub(crate) fn inputs(
        &self,
        key: &CompiledPlanKey,
        diagnostics: Option<&mut crate::native::DiagnosticSpecs>,
    ) -> Result<TargetStepInputs, StepBuildError> {
        TargetStepInputs::build(
            self.device_id,
            self.geometry,
            self.plan,
            self.weights,
            self.state_plan,
            key,
            self.graph_captured,
            diagnostics,
        )
    }

    // Resolve against the original external ports, after any admitted
    // source override and before fusion determines scratch elision.
    fn resolve_entries(
        &self,
        key: &CompiledPlanKey,
        layout: &StepGraphLayout,
        regions: &mut bind::TargetRegionSpecs,
    ) -> Result<(), StepGraphError> {
        bind::resolve_target_entries(
            self.geometry, self.plan, self.weights, self.state_plan, layout,
            &mut regions.entry_specs, key.workload.as_ref(),
        )
    }

    fn valuation(
        key: &CompiledPlanKey,
        layout: &StepGraphLayout,
        graph: &seismic::kernel::ComposedStepGraph,
    ) -> Option<BTreeMap<usize, seismic::measure::pricing::ObservedHistory>> {
        match key.workload.as_ref().map(|work| &work.history) {
            Some(HistoryInput::Observed(tokens)) => {
                let history = layout.observed_history(graph, |block| tokens.get(&block).cloned());
                assert_eq!(history.len(), tokens.len());
                Some(history)
            }
            Some(HistoryInput::Runtime) | None => None,
        }
    }

    fn scan_valuation(
        key: &CompiledPlanKey,
        layout: &StepGraphLayout,
        graph: &seismic::kernel::ComposedStepGraph,
    ) -> Option<BTreeMap<usize, seismic::measure::pricing::RecurrentScanVisits>> {
        match key.workload.as_ref().map(|work| &work.scan_visits) {
            Some(ScanVisitsInput::Observed(by_block)) if !by_block.is_empty() => {
                let observed =
                    layout.observed_scan_visits(graph, |block| by_block.get(&block).cloned());
                assert_eq!(observed.len(), by_block.len());
                Some(observed)
            }
            Some(ScanVisitsInput::Observed(_) | ScanVisitsInput::Runtime) | None => None,
        }
    }

    pub(crate) fn form(
        &self,
        key: &CompiledPlanKey,
        region_cache: &mut FormedRegionCompileCache,
    ) -> Result<FormedTargetStep, StepBuildError> {
        self.form_inputs(key, region_cache, self.inputs(key, None)?)
    }

    pub(crate) fn form_inputs(
        &self,
        key: &CompiledPlanKey,
        region_cache: &mut FormedRegionCompileCache,
        inputs: TargetStepInputs,
    ) -> Result<FormedTargetStep, StepBuildError> {
        let projection = self.project(key, inputs)?;
        let (fused_plan, elided_scratch) = self.select(key, region_cache, &projection)?;
        let plan = seismic::step::compile(fused_plan.graph().clone(), self.charges)?;
        Ok(FormedTargetStep { layout: projection.layout, fused_plan, elided_scratch, plan })
    }

    fn project(
        &self,
        key: &CompiledPlanKey,
        mut inputs: TargetStepInputs,
    ) -> Result<TargetStepInputs, StepBuildError> {
        if let Some(overrides) = self.source_overrides.filter(|m| !m.is_empty()) {
            let producers = trial::state_producers(&inputs.layout, &inputs.graph);
            for (index, spec) in inputs.regions.entry_specs.iter_mut().enumerate() {
                if let Some(&source) = overrides.get(&spec.entry_name) {
                    // Cold shapes can consume pages written by another shape.
                    // No active generation on this key does not imply an empty history.
                    if source != spec.source && producers.values().any(|nodes| nodes[index]) {
                        return Err(StepGraphError::DispatchFailed(format!(
                            "changing {} can alter persistent state, reset or migrate history before reloading",
                            spec.entry_name,
                        )).into());
                    }
                    spec.source = source;
                }
            }
        }
        self.resolve_entries(key, &inputs.layout, &mut inputs.regions)?;
        Ok(inputs)
    }

    fn select(
        &self,
        key: &CompiledPlanKey,
        region_cache: &mut FormedRegionCompileCache,
        projection: &TargetStepInputs,
    ) -> Result<(FusedStepPlan, ElidedScratchSet), StepBuildError> {
        let TargetStepInputs { graph, scratch, layout, regions } = projection;
        let history = Self::valuation(key, layout, graph);
        let scan_visits = Self::scan_valuation(key, layout, graph);
        // Every participant projects the group's agreed answer onto its
        // local pre-fusion producer IDs. No rank chooses a protocol here.
        let exchanges;
        let mut search = self.search;
        if let Some(history) = &history {
            search = search.with_history_tokens(history);
        }
        if let Some(scan_visits) = &scan_visits {
            search = search.with_scan_visits(scan_visits);
        }
        if let Some(shared) = self.rank_exchanges {
            exchanges = shared.project(&layout.reductions, &key.precision)?;
            search = search.with_exchanges(&exchanges);
        } else if !layout.reductions.is_empty() {
            return Err(StepGraphError::DispatchFailed(
                "rank publication needs an admitted collective group".into(),
            ).into());
        }
        let fused_plan = fuse_step_graph_with_regions(
            self.device,
            graph,
            scratch,
            &regions.entry_specs,
            &regions.wire_to_scratch_slot,
            key.step_key.row_class.regime(),
            u32::try_from(key.dispatch_rows()).map_err(|_| {
                StepGraphError::DispatchFailed("decoder dispatch rows exceed u32".into())
            })?,
            &key.precision,
            search,
            region_cache,
        )?;
        let elided_scratch = fused_plan.region_plan().partition_plan()
            .fully_elided_backings(&regions.elidable_wire_tags);
        Ok((fused_plan, elided_scratch))
    }
}

/// One independent scratch + template + in-flight tracking slot inside
/// [`CompiledRowPlanRuntime`] so two consecutive pipelined decode steps
/// (`--lookahead on`) can overlap on the GPU without sharing host-uploaded
/// metadata or device activation scratch buffers.
struct ScratchSlotRuntime {
    scratch: StepScratchBuffers,
    /// Bind-once step execution template with pre-resolved `Arc<FormedCompiledKernel>`
    /// handles, static tensor/scalar arguments, and O(1) dynamic slots bound
    /// specifically to `self.scratch`.
    template: Option<BoundStepTemplate>,
    /// Most recent in-flight submission using `self.scratch` so a subsequent
    /// step reusing this slot never mutates host-uploaded scratch buffers while
    /// this slot's `ExecutionHazardPin`s are still active on the device.
    last_in_flight: Option<Arc<SharedOutcome>>,
}

/// Mutable per-generation execution state protected inside [`CompiledRowPlan`].
struct CompiledRowPlanRuntime {
    plan: CompiledStepPlan,
    /// Double-buffered A/B scratch slots (`slots[0]` allocated at compile time;
    /// `slots[1]` allocated lazily on the first overlapping pipelined step so
    /// synchronous and prefill paths incur zero extra memory or template builds).
    slots: [Option<ScratchSlotRuntime>; 2],
    /// Index (`0` or `1`) of the most recently dispatched scratch slot.
    last_slot: usize,
    /// Template builds for serving, excluding private comparison bindings.
    template_builds: u64,
    last_reported_mode: Option<StepExecutionMode>,
}

impl Drop for CompiledRowPlanRuntime {
    fn drop(&mut self) {
        for slot in self.slots.iter_mut().flatten() {
            if let Some(prev) = slot.last_in_flight.take() {
                let _ = prev.wait_retired();
            }
        }
    }
}

/// One compiled row-class executable generation owned by [`GenerationRegistry`]
/// inside [`DecoderProgram`].
pub struct CompiledRowPlan {
    #[cfg(feature = "machine-line")]
    trace_family: Box<str>,
    rank_exchanges: Option<Arc<RankExchanges>>,
    projection: Arc<TargetStepInputs>,
    fused_plan: FusedStepPlan,
    /// Execution uses the pinned generation's arithmetic, including during
    /// private evaluation while the current generation is still serving.
    precision: PrecisionContract,
    state_producers: BTreeMap<StateRole, [u8; 32]>,
    /// Ordered native artifacts, launch layouts and graph compatibility.
    code_digest: [u8; 32],
    elided_scratch: ElidedScratchSet,
    /// Reusable per-row-class pool of demand-scoped output buffers (charged
    /// directly through `DecoderProgram`'s embedder `Charges` and retained
    /// while idle).
    output_pool: StepOutputPool,
    runtime: Mutex<CompiledRowPlanRuntime>,
}

impl CompiledRowPlan {
    /// Derive diagnostics and trial contracts from the same projection
    /// that feeds selection. Serving retains no second copy of the bindings.
    fn singleton_entries(&self) -> impl Iterator<Item = crate::inventory::KernelSpecialization> + '_ {
        let regime = self.projection.layout.row_class.regime();
        self.projection.regions.entry_specs.iter().cloned()
            .map(move |spec| crate::inventory::KernelSpecialization::from_region(spec, regime))
    }

    /// Deterministic SHA-256 digest of this generation's compiled code and graph.
    #[inline]
    pub fn compiled_code_digest(&self) -> [u8; 32] {
        self.code_digest
    }
}

/// Error returned when hot-reloading a compiled row-class generation on
/// [`DecoderProgram`].
#[derive(Debug)]
pub enum TargetReloadError {
    Build(StepBuildError),
    Generation(GenerationError),
    Trial(String),
}

impl fmt::Display for TargetReloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Build(e) => write!(f, "target hot-reload build failed: {e}"),
            Self::Generation(e) => write!(f, "target hot-reload generation error: {e}"),
            Self::Trial(e) => write!(f, "target private trial failed: {e}"),
        }
    }
}

impl std::error::Error for TargetReloadError {}

impl From<StepBuildError> for TargetReloadError {
    fn from(e: StepBuildError) -> Self {
        Self::Build(e)
    }
}

impl From<GenerationError> for TargetReloadError {
    fn from(e: GenerationError) -> Self {
        Self::Generation(e)
    }
}

/// Outcome of submitting one step plan asynchronously via [`execute_step_plan`].
struct StepExecutionOutcome {
    mode: StepExecutionMode,
    completion: StepCompletion,
    commits: CommitSpan,
    readout: Option<TargetReadoutGraphResult>,
    device_selected_tokens: Option<GraphOutputTensor>,
    stored_reads: Vec<StoredRead>,
    router_captures: Vec<bind::RouterCapture>,
}

/// Result of [`DecoderProgram::execute_step`] or [`DirectStepSubmission::finish`].
pub struct DirectStepResult {
    pub readout: Option<TargetReadoutGraphResult>,
    pub commits: CommitSpan,
}

/// Non-blocking direct step submission returned by [`DecoderProgram::submit_step`]
/// and [`DecoderProgram::submit_step_with_cancel`].
///
/// Field drop order is load-bearing: `completion` drops first so the device
/// step drains and releases its [`PinnedStepCompletion`] / [`GenerationPin`]
/// before `readout` or any pinned `_device_selected_tokens` drop.
pub struct DirectStepSubmission {
    pub(crate) mode: StepExecutionMode,
    pub(crate) step_generation: u64,
    completion: StepCompletion,
    commits: CommitSpan,
    readout: Option<TargetReadoutGraphResult>,
    _device_selected_tokens: Option<GraphOutputTensor>,
}

impl DirectStepSubmission {
    /// Executable [`GenerationId`] pinned by this in-flight submission.
    #[inline]
    pub fn generation_id(&self) -> GenerationId {
        self.completion.generation_id()
    }

    /// Non-blocking poll returning `true` once device execution has completed.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.completion.is_complete()
    }

    /// Block until device completion, release the [`GenerationPin`], and
    /// return the step's readout and commit span.
    pub fn finish(mut self) -> Result<DirectStepResult, SubmitError> {
        self.completion.result().map_err(SubmitError::Device)?;
        Ok(DirectStepResult {
            readout: self.readout,
            commits: self.commits,
        })
    }
}

/// Physical stack layouts and ring record counts are fixed for a bank's
/// lifetime. Placement, leases and ring incarnations remain live issue facts.
struct StreamedExperts {
    bank: Arc<crate::experts::ExpertBank>,
    shapes: Arc<bind::workload::ExpertShapes>,
}

/// Full-model Seismic target program implementing [`crate::TargetProgram`]
/// (`entry -> N blocks -> readout -> sample`).
///
/// All device allocations (rotary/ngram tables, per-row-class scratch buffers,
/// output pools, metadata uploads, and `StepScratchArena` workspaces) are
/// charged exclusively through `charges` (the ONE real embedder `Ledgers`
/// `Charges`).
pub struct DecoderProgram {
    device: Device,
    charges: seismic::Charges,
    device_id: DeviceId,
    geometry: Decoder,
    plan: TargetProgramPlan,
    state_plan: Option<StateResourcePlan>,
    precision: PrecisionContract,
    support: ModelSupport,
    weights: TargetWeights,
    /// Optional nonresident/streamed [`crate::experts::ExpertBank`] owned by
    /// the load (`None` when experts are resident in `weights.sublayers`).
    expert_bank: Option<StreamedExperts>,
    /// Optional per-layer entry (PLE) weights and streamed table (`None` for
    /// models without `decoder.entry.per_layer`).
    per_layer: Option<crate::resident_weights::ResidentPerLayer>,
    rotary: Vec<Option<RotaryBuffers>>,
    ngram_tables: Vec<Option<NGramBuffers>>,
    region_cache: FormedRegionCompileCache,
    /// Source closure admitted by the last successful private trial.
    /// A candidate's inputs never replace these before group publication.
    source_overrides: HashMap<String, &'static str>,
    /// Single-owner hot-reload generation registry owning every compiled
    /// row-class executable generation (`G1 -> G2 -> ...`).
    generation_registry: Arc<GenerationRegistry<CompiledRowPlan>>,
    /// Registered compiled row-class families currently published in
    /// `generation_registry`.
    registered_families: HashMap<CompiledPlanKey, FamilyId>,
    /// Certified KV-depth reuse windows for registered `RowClass::Decode`
    /// families so steady-state decode tokens inside a verified optimal regime
    /// reuse the admitted family + `CUgraphExec` in O(1) with zero search.
    history_windows: HashMap<FamilyId, HistoryReuseWindow>,
    #[cfg(test)]
    decode_plan_searches: std::sync::atomic::AtomicU64,
    rank_row_lru: Vec<RowClass>,
    next_candidate_id: u64,
    /// Cached `StateStore` bindings + pre-resolved KV/NGram/Indexer views
    /// invalidated automatically whenever backing slabs or arenas change.
    cached_state: Option<CachedState>,
    /// Cached `StateShapes` for `StepStateSource::Direct` steps, keyed by
    /// `StateBackingIdentity` so steady-state direct decode avoids re-observing
    /// state shapes on every token.
    direct_state_shapes: Option<(StateBackingIdentity, Arc<bind::workload::StateShapes>)>,
    state_generation: u64,
    waiter: CompletionWaiter,
    /// Last in-flight step that read from a streamed `DeviceTable` embedding.
    /// Awaited before the next step calls `DeviceTable::indices` so slot
    /// eviction/refill never races with an active GPU gather across separate
    /// submissions, multi-step chains, or cancellations.
    last_streamed_embedding_outcome: Option<Arc<SharedOutcome>>,
    step_counter: u64,
    router_captures: Vec<bind::RouterCapture>,
    graph_captured: bool,
    /// Rows with explicitly released graph holds stay direct until eviction.
    released_graph_rows: std::collections::BTreeSet<usize>,
    /// Per-row-bucket storage delta above `VERIFY_ROWS` computed once from
    /// [`bind::target_plan_storage`] (same single authority as
    /// `ResourcePlan::scratch_demand`), keyed by sealed prefill row bucket.
    prefill_buckets: BTreeMap<u64, crate::memory::ClaimDemand>,
    /// The load's owner and reachable stores jointly authorize each step's workspace.
    /// `None` only in standalone tallied unit tests without a `DeviceLedgers`.
    ledgers: Option<crate::memory::ledger::ScopedGroup>,
}

fn max_claim_demand(
    a: crate::memory::ClaimDemand,
    b: crate::memory::ClaimDemand,
) -> crate::memory::ClaimDemand {
    crate::memory::ClaimDemand {
        device: a.device.max(b.device),
        upload: a.upload.max(b.upload),
        shared: a.shared.max(b.shared),
        staged: a.staged.max(b.staged),
        host: a.host.max(b.host),
    }
}

fn compute_prefill_buckets(
    geometry: &Decoder,
    plan: &TargetProgramPlan,
    state_plan: &StateResourcePlan,
    streamed_embedding: bool,
    device: &Device,
) -> Result<BTreeMap<u64, crate::memory::ClaimDemand>, String> {
    let by_rows = state_plan.decoder_row_storage_projection(
        geometry,
        plan,
        streamed_embedding,
        Some(device),
    )?;
    let verify_rows = magnitude_kernels::entries::constants::VERIFY_ROWS as usize;
    let mut floor_demand = crate::memory::ClaimDemand::default();
    let mut running_delta = crate::memory::ClaimDemand::default();
    let mut buckets = BTreeMap::new();
    for (rows, (peak_activation, peak_output, _)) in by_rows {
        let total = peak_activation
            .checked_plus(peak_output)
            .ok_or_else(|| "decoder row storage overflows".to_owned())?;
        if rows <= verify_rows {
            floor_demand = max_claim_demand(floor_demand, total);
        } else {
            let delta = crate::memory::ClaimDemand {
                device: total.device.saturating_sub(floor_demand.device),
                upload: total.upload.saturating_sub(floor_demand.upload),
                shared: total.shared.saturating_sub(floor_demand.shared),
                staged: total.staged.saturating_sub(floor_demand.staged),
                host: total.host.saturating_sub(floor_demand.host),
            };
            running_delta = max_claim_demand(running_delta, delta);
            buckets.insert(rows as u64, running_delta);
        }
    }
    Ok(buckets)
}

impl DecoderProgram {
    /// Exact individual device buffer sizes allocated onto startup `charges`
    /// during [`Self::new`] (`RotaryBuffers` + `NGramBuffers`).
    pub fn binding_constants_allocations(decoder: &Decoder) -> Result<Vec<u64>, String> {
        let mut allocs = RotaryBuffers::allocation_sizes(decoder)?;
        allocs.extend(NGramBuffers::allocation_sizes(decoder));
        Ok(allocs)
    }

    /// Construct a [`DecoderProgram`] charging startup binding constants
    /// through `charges`, runtime per-row-class step scratch/arenas/outputs
    /// through `ledgers.growing_charges(device, CommittedKind::Scratch)`, and
    /// admitting residual step workspaces through `ledgers`
    /// (`prepare -> admit_residual -> execute_async`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        charges: &seismic::Charges,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        catalog: TargetCatalog,
        resident: &ResidentTarget,
        geometry: Decoder,
        plan: TargetProgramPlan,
        state_plan: StateResourcePlan,
        device_id: DeviceId,
    ) -> Result<Self, TargetProgramError> {
        let device = catalog.device().clone();
        let mut program = Self::from_resident_with_charges(
            charges,
            catalog,
            resident,
            geometry,
            plan,
            Some(state_plan),
            device_id,
        )?;
        program.charges = ledgers.growing_charges(
            &device,
            crate::memory::ledger::CommittedKind::Scratch,
        );
        program.ledgers = Some(ledgers.store_group());
        Ok(program)
    }

    /// Attach real [`crate::memory::ledger::DeviceLedgers`] so every step runs
    /// through linear `prepare -> admit_residual -> execute_async`.
    pub fn with_ledgers(mut self, ledgers: &crate::memory::ledger::DeviceLedgers) -> Self {
        self.ledgers = Some(ledgers.store_group());
        self
    }

    /// Construct a [`DecoderProgram`] from a [`ResidentTarget`] with an
    /// optional [`StateResourcePlan`], exercising the full resident-weight
    /// binding and `StoredTable` attachment path.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_resident_with_charges(
        charges: &seismic::Charges,
        catalog: TargetCatalog,
        resident: &ResidentTarget,
        geometry: Decoder,
        plan: TargetProgramPlan,
        state_plan: Option<StateResourcePlan>,
        device_id: DeviceId,
    ) -> Result<Self, TargetProgramError> {
        let _support = supports_target_plan(&geometry, &plan)?;
        let streamed_bank = resident
            .bank
            .as_ref()
            .filter(|b| !b.is_resident_whole())
            .cloned();
        let weights = TargetWeights::from_resident(resident, &geometry)
            .map_err(TargetProgramError::Weights)?;
        let mut program = Self::from_weights_with_charges(
            charges,
            catalog,
            weights,
            geometry,
            plan,
            state_plan,
            device_id,
        )?;
        if let Some(bank) = streamed_bank {
            let shapes = bind::workload::ExpertShapes::observe(&bank, &program.plan)
                .map_err(TargetProgramError::Weights)?;
            program.expert_bank = Some(StreamedExperts { bank, shapes: Arc::new(shapes) });
        }
        program.per_layer = resident.per_layer.clone();
        NGramBuffers::attach_stored_tables(&mut program.ngram_tables, resident)
            .map_err(TargetProgramError::Weights)?;
        Ok(program)
    }

    /// Construct a [`DecoderProgram`] from already bound [`TargetWeights`]
    /// using `charges` for all device scratch, output, arena, and metadata
    /// allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights_with_charges(
        charges: &seismic::Charges,
        catalog: TargetCatalog,
        weights: TargetWeights,
        geometry: Decoder,
        plan: TargetProgramPlan,
        state_plan: Option<StateResourcePlan>,
        device_id: DeviceId,
    ) -> Result<Self, TargetProgramError> {
        let support = supports_target_plan(&geometry, &plan)?;
        let (device, precision, region_cache) = catalog.into_decoder();
        let prefill_buckets = match state_plan.as_ref() {
            Some(state) => compute_prefill_buckets(
                &geometry,
                &plan,
                state,
                weights.embedding_table.is_streamed(),
                &device,
            )
            .map_err(|err| TargetProgramError::Build(StepBuildError::StepGraph(StepGraphError::DispatchFailed(err))))?,
            None => BTreeMap::new(),
        };
        let owned_charges = charges.share();
        let rotary = RotaryBuffers::for_decoder(&owned_charges, &geometry)
            .map_err(TargetProgramError::Rotary)?;
        let ngram_tables = NGramBuffers::for_decoder(&owned_charges, &geometry)
            .map_err(TargetProgramError::Rotary)?;
        let waiter = CompletionWaiter::spawn().map_err(TargetProgramError::Waiter)?;
        Ok(Self {
            device,
            charges: owned_charges,
            device_id,
            geometry,
            plan,
            state_plan,
            precision,
            support,
            weights,
            expert_bank: None,
            per_layer: None,
            rotary,
            ngram_tables,
            region_cache,
            source_overrides: HashMap::new(),
            generation_registry: Arc::default(),
            registered_families: HashMap::new(),
            history_windows: HashMap::new(),
            #[cfg(test)]
            decode_plan_searches: std::sync::atomic::AtomicU64::new(0),
            rank_row_lru: Vec::new(),
            next_candidate_id: 1,
            cached_state: None,
            direct_state_shapes: None,
            state_generation: 0,
            waiter,
            last_streamed_embedding_outcome: None,
            step_counter: 0,
            router_captures: Vec::new(),
            graph_captured: TargetStepInputs::DEFAULT_CAPTURE,
            released_graph_rows: Default::default(),
            prefill_buckets,
            ledgers: None,
        })
    }

    /// Construct a [`DecoderProgram`] from already bound [`TargetWeights`]
    /// on a standalone tallied device (tests only).
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        catalog: TargetCatalog,
        weights: TargetWeights,
        geometry: Decoder,
        plan: TargetProgramPlan,
        state_plan: Option<StateResourcePlan>,
        device_id: DeviceId,
    ) -> Result<Self, TargetProgramError> {
        let charges = seismic::Charges::tally(catalog.device());
        Self::from_weights_with_charges(
            &charges,
            catalog,
            weights,
            geometry,
            plan,
            state_plan,
            device_id,
        )
    }

    /// Submit a single step non-blockingly from packed [`StepLaunchMetadata`]
    /// and [`StateBindings`], pinning the active generation in
    /// [`GenerationRegistry`] via [`PinnedStepCompletion`] until the
    /// returned [`DirectStepSubmission`] finishes or drops.
    pub fn submit_step(
        &mut self,
        metadata: &StepLaunchMetadata,
        state: &StateBindings,
    ) -> Result<DirectStepSubmission, SubmitError> {
        self.submit_step_with_cancel(metadata, state, None)
    }

    /// Submit a single step non-blockingly with an optional [`StepCancellationToken`].
    pub fn submit_step_with_cancel(
        &mut self,
        metadata: &StepLaunchMetadata,
        state: &StateBindings,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<DirectStepSubmission, SubmitError> {
        self.submit_rank_step(metadata, state, cancel, None, None, CollectivePrecisionPolicy::DeterministicF32)
    }

    pub(crate) fn bind_readout_shard(&mut self, shard: crate::mesh::RankReadoutVocab) -> Result<(), String> {
        if shard.vocab_len == 0 {
            return Ok(());
        }
        if shard.slice_output_weight_view {
            let state::OutputWeights::Packed(output) = &mut self.weights.output else {
                return Err("progressive output cannot be sliced as a packed readout".into());
            };
            let view = output.values.tensor().slice_leading(
                shard.vocab_start, shard.vocab_start + shard.vocab_len,
            ).map_err(|err| format!("slice rank readout: {err}"))?;
            output.values = state::BufferBinding::from_tensor(&view, output.values.geometry().allocation_id);
        }
        self.geometry.exit.unpadded_vocabulary = Some(shard.vocab_len);
        if let Some(state) = self.state_plan.as_ref() {
            self.prefill_buckets = compute_prefill_buckets(
                &self.geometry,
                &self.plan,
                state,
                self.weights.embedding_table.is_streamed(),
                &self.device,
            )?;
        }
        Ok(())
    }

    /// Exact per-contract prefill scratch/output delta above `VERIFY_ROWS` for
    /// `(places, max_rows)`, backed by [`bind::target_plan_storage`].
    ///
    /// Returns zero demand for `places == 0`, for 1-place batches with
    /// `max_rows <= VERIFY_ROWS`, or when no prefill bucket above `VERIFY_ROWS`
    /// exists. For `places == 1` with `max_rows > VERIFY_ROWS`, returns the
    /// smallest sealed prefill row bucket `>= max_rows` (capped to the largest
    /// bucket). For `places >= 2` or `max_rows == None`, returns the worst-case
    /// prefill bucket delta.
    pub(crate) fn prefill_demand_for(
        &self,
        places: usize,
        max_rows: Option<u64>,
    ) -> crate::memory::ClaimDemand {
        if places == 0 || self.prefill_buckets.is_empty() {
            return crate::memory::ClaimDemand::default();
        }
        if places == 1 {
            if let Some(rows) = max_rows {
                if rows <= magnitude_kernels::entries::constants::VERIFY_ROWS {
                    return crate::memory::ClaimDemand::default();
                }
                if let Some((_, &demand)) = self.prefill_buckets.range(rows..).next() {
                    return demand;
                }
            }
        }
        *self
            .prefill_buckets
            .values()
            .next_back()
            .expect("non-empty prefill_buckets")
    }

    /// Device-contract prefill scratch/output delta above `VERIFY_ROWS` for
    /// `(places, max_rows)`.
    pub(crate) fn prefill_arena_bytes_for(&self, places: usize, max_rows: Option<u64>) -> u64 {
        self.prefill_demand_for(places, max_rows).device
    }

    /// Resolve the exact [`SelectionMode`] that `AdmittedSelectionPlan` selects
    /// for `(row_class, demand, has_mask, selection)`. Returns `None` when the
    /// combination would be rejected by selection admission.
    fn expected_selection_mode(
        &self,
        row_class: RowClass,
        demand: Demand,
        has_mask: bool,
        selection: PrefillSelection,
    ) -> Option<SelectionMode> {
        if !demand.contains(Demand::SELECT) {
            return Some(SelectionMode::None);
        }
        let default_mode = SelectionMode::default_for(&self.plan, row_class, demand);
        if default_mode == SelectionMode::RankMax {
            if selection.has_select_subset || selection.any_shapes || has_mask {
                return None;
            }
            return Some(SelectionMode::RankMax);
        }
        if selection.has_select_subset {
            return Some(SelectionMode::Shaped);
        }
        if default_mode == SelectionMode::Certified
            && selection.out_rows_count <= builder::MAX_CERTIFIED_ROWS
            && selection.all_certifiable
        {
            return Some(SelectionMode::Certified);
        }
        if !selection.any_shapes {
            Some(SelectionMode::DirectUnshaped)
        } else {
            Some(SelectionMode::Shaped)
        }
    }

    /// Whether a live compiled family currently holds allocated
    /// `StepScratchBuffers` matching the exact static key geometry in `query`
    /// (rows bucket, segments, demand, selection mode, mask, overlays, and
    /// active precision).
    ///
    /// Strictly separate from [`Self::prefill_arena_bytes_for`] (which returns
    /// an upper-bound sizing estimate). Returns `true` only when no elastic
    /// prefill arena is needed (`places == 0`, empty `prefill_buckets`, or
    /// `places == 1` with `rows <= VERIFY_ROWS`), OR when an exact matching
    /// compiled family is live in `registered_families`. When `arena > 0` and
    /// `query` is [`PrefillCoverageQuery::Unproved`] (e.g. unknown segments or
    /// demand) or `places > 1`, returns `false` so callers never phantom-reuse
    /// a backing that `prepare_row_class_slot` / `ensure_compiled_plan` will
    /// evict or bypass.
    ///
    /// Note: this proves **live static key-geometry compatibility** (an active
    /// family for the exact `CompiledPlanKey` variant is resident and will not
    /// be evicted by `prepare_row_class_slot`), NOT guaranteed zero-allocation
    /// recyclability if a subsequent step changes dynamic workload specialization
    /// (`elided_scratch`) or overlaps a busy in-flight slot (which allocates
    /// under `DecoderProgram`'s own `Charges` ledger).
    pub(crate) fn live_prefill_arena_covers(
        &self,
        places: usize,
        query: PrefillCoverageQuery,
    ) -> bool {
        if places == 0 || self.prefill_buckets.is_empty() {
            return true;
        }
        if places == 1
            && query
                .rows()
                .is_some_and(|rows| rows <= magnitude_kernels::entries::constants::VERIFY_ROWS)
        {
            return true;
        }
        if places > 1 {
            return false;
        }
        let PrefillCoverageQuery::Exact(shape) = query else {
            return false;
        };
        let Some((&bucket, _)) = self.prefill_buckets.range(shape.rows..).next() else {
            return false;
        };
        let expected_class = RowClass::from_shape(bucket as usize, shape.segments.get());
        let expected_mask = shape.demand.contains(Demand::SELECT) && shape.has_mask;
        let Some(expected_mode) =
            self.expected_selection_mode(expected_class, shape.demand, expected_mask, shape.selection)
        else {
            return false;
        };
        self.registered_families.keys().any(|key| {
            key.step_key.row_class == expected_class
                && key.step_key.demand_bits == shape.demand.bits()
                && key.selection_mode == expected_mode
                && key.has_mask == expected_mask
                && key.overlays == shape.overlays
                && key.router_probes.is_empty()
                && key.precision == self.precision
        })
    }

    pub(crate) fn rank_owner(&self) -> Option<crate::memory::ledger::Owner> {
        self.ledgers.as_ref().map(|group| group.changes().own())
    }

    pub(crate) fn retained_row_classes(&self) -> usize {
        self.registered_families.keys().map(|key| key.step_key.row_class)
            .collect::<std::collections::BTreeSet<_>>().len()
    }

    /// Ensure room in `rank_row_lru` (and at most one segment geometry per row
    /// count) before allocating scratch for `class`. Does not record `class` in
    /// `rank_row_lru` until `registered_families` actually holds it, so failed
    /// compilations never leave ghost entries in the LRU.
    fn prepare_row_class_slot(&mut self, class: RowClass) {
        if self.registered_families.keys().any(|k| {
            k.step_key.row_class.rows() == class.rows() && k.step_key.row_class != class
        }) {
            self.evict_rows(|rows| rows == class.rows());
        }
        self.rank_row_lru.retain(|previous| {
            self.registered_families
                .keys()
                .any(|k| k.step_key.row_class == *previous)
        });
        if !self.rank_row_lru.contains(&class)
            && self.rank_row_lru.len() >= crate::mesh::MAX_RETAINED_ROW_CLASSES
        {
            let oldest = self
                .rank_row_lru
                .iter()
                .position(|r| r.is_prefill())
                .or_else(|| self.rank_row_lru.iter().position(|r| !r.is_decode()))
                .expect("at most one decode class");
            let victim = self.rank_row_lru.remove(oldest);
            self.evict_rows(|rows| rows == victim.rows());
        }
    }

    /// Move `class` (which MUST already be registered in `registered_families`)
    /// to the MRU end of `rank_row_lru`, maintaining exact set equality between
    /// `rank_row_lru` and the distinct row classes in `registered_families`.
    fn record_row_class_lru(&mut self, class: RowClass) {
        self.rank_row_lru.retain(|&previous| previous != class);
        self.rank_row_lru.push(class);
        #[cfg(debug_assertions)]
        self.debug_assert_lru_invariant();
    }

    #[cfg(debug_assertions)]
    fn debug_assert_lru_invariant(&self) {
        let registered: std::collections::BTreeSet<RowClass> = self
            .registered_families
            .keys()
            .map(|k| k.step_key.row_class)
            .collect();
        let tracked: std::collections::BTreeSet<RowClass> =
            self.rank_row_lru.iter().copied().collect();
        assert_eq!(
            tracked.len(),
            self.rank_row_lru.len(),
            "rank_row_lru must contain no duplicate row classes: {:?}",
            self.rank_row_lru
        );
        assert_eq!(
            tracked, registered,
            "rank_row_lru must match distinct registered_families row classes"
        );
        assert!(
            self.rank_row_lru.len() <= crate::mesh::MAX_RETAINED_ROW_CLASSES,
            "retained row classes ({}) exceeded MAX_RETAINED_ROW_CLASSES ({})",
            self.rank_row_lru.len(),
            crate::mesh::MAX_RETAINED_ROW_CLASSES
        );
    }

    pub(crate) fn has_row_count(&self, rows: u64) -> bool {
        self.registered_families.keys().any(|k| k.step_key.row_class.rows() as u64 == rows)
    }

    pub(crate) fn rank_workspace(&self) -> Result<crate::memory::ClaimDemand, String> {
        self.state_plan.as_ref().expect("sharded ranks bind a state plan")
            .rank_workspace(&self.geometry, &self.plan, &self.device)
    }

    pub(crate) fn release_graphs(&mut self, rows: u64) {
        if self.has_row_count(rows) {
            self.evict_rows(|n| n as u64 == rows);
            self.released_graph_rows.insert(rows as usize);
        }
    }

    fn detach_rows_with_snapshot(
        &mut self,
        evict: impl Fn(usize) -> bool,
    ) -> (bind::AllocationSnapshot, Vec<GenerationPin<CompiledRowPlan>>) {
        self.released_graph_rows.retain(|&rows| !evict(rows));
        self.rank_row_lru.retain(|r| !evict(r.rows()));
        let mut allocated = bind::AllocationSnapshot::default();
        let mut retired = Vec::new();
        self.registered_families.retain(|key, family| {
            if !evict(key.step_key.row_class.rows()) {
                return true;
            }
            let pin = self.generation_registry.pin_current(family).expect("row family registered");
            {
                let row = pin.payload();
                let runtime = row.runtime.lock().expect("row workspace lock");
                for slot in runtime.slots.iter().flatten() {
                    allocated.activation(&slot.scratch);
                }
                allocated.idle_outputs(&row.output_pool);
            }
            seismic::host_trace::event("row_generation", "evict", || format!("{} row eviction", family.0));
            assert!(self.generation_registry.remove_family(family));
            self.history_windows.remove(family);
            retired.push(pin);
            false
        });
        (allocated, retired)
    }

    /// Detach every cached row family matching `evict` synchronously while
    /// keeping its compiled buffers alive in the returned closure so the caller
    /// can drop them outside any ledger lock or on the async release worker.
    pub(crate) fn detach_rows(
        &mut self,
        evict: impl Fn(usize) -> bool,
    ) -> Option<Box<dyn FnOnce() + Send>> {
        let (_, retired) = self.detach_rows_with_snapshot(evict);
        (!retired.is_empty()).then(|| Box::new(move || drop(retired)) as Box<dyn FnOnce() + Send>)
    }

    pub(crate) fn evict_rows(&mut self, evict: impl Fn(usize) -> bool) -> u64 {
        let (allocated, retired) = self.detach_rows_with_snapshot(evict);
        drop(retired);
        allocated.released_bytes()
    }

    #[cfg(test)]
    pub(crate) fn row_workspace(&self, rows: usize, segments: usize) -> Option<(u64, u64)> {
        let mut largest = None;
        let mut total = 0u64;
        for (key, family) in &self.registered_families {
            let class = key.step_key.row_class;
            if class.rows() != rows || class.segments() != segments {
                continue;
            }
            let pin = self.generation_registry.pin_current(family).expect("row family registered");
            let runtime = pin.payload().runtime.lock().expect("row workspace lock");
            for slot in runtime.slots.iter().flatten() {
                let mut storage = bind::AllocationSnapshot::default();
                storage.activation(&slot.scratch);
                let bytes = storage.held_bytes();
                largest = Some(bytes.max(largest.unwrap_or(0)));
                total = total.checked_add(bytes).expect("live row slots fit physical memory");
            }
        }
        largest.map(|peak| (peak, total))
    }

    /// Streamed experts can introduce host decisions between reductions.
    /// Qualification has no calibrated collective service contract.
    pub(crate) fn permits_whole_step(&self, class: RowClass) -> bool {
        class.is_decode()
            && self.captures_target(class)
            && self.device.backend() == seismic::BackendName::Cuda
            && self.expert_bank.is_none()
            && !self.device.is_qualification()
    }

    pub(crate) fn rank_participation(
        &self,
        target: &seismic::group::CollectiveTarget,
        row_class: RowClass,
        demand: Demand,
        overlays: usize,
    ) -> Result<RankParticipation, String> {
        if let Some(pin) = self.compiled_plan_for(row_class, demand) {
            if let Some(active) = &pin.payload().rank_exchanges {
                if target.same_opening(&active.target) {
                    return Ok(RankParticipation::Active(Arc::clone(active)));
                }
            }
        }
        let key = self.default_compiled_key(row_class, demand);
        let (_, _, layout) = build_target_step_graph_with_specs(
            self.device_id, &self.geometry, &self.plan, self.state_plan.as_ref(),
            row_class, demand, key.selection_mode, overlays, &key.router_probes, self.captures_target(row_class),
        ).map_err(|err| err.to_string())?;
        Ok(RankParticipation::Required(reduction::ReductionSequence::new(
            &layout.reductions, &key.precision,
        )))
    }

    pub(crate) fn submit_rank_step(
        &mut self,
        metadata: &StepLaunchMetadata,
        state: &StateBindings,
        cancel: Option<&StepCancellationToken>,
        rank: Option<(&RankInputs, u64, &Arc<RankExchanges>)>,
        dispatcher: Option<&mut dyn CollectiveEffectDispatcher>,
        wire: CollectivePrecisionPolicy,
    ) -> Result<DirectStepSubmission, SubmitError> {
        let _host_phase = seismic::host_trace::device_phase(seismic::host_trace::Phase::Plan, || self.device.device_id().to_string());
        let input = StepUploadView::from_metadata(metadata);
        let selection = input
            .admit_selection_with_masks(&self.geometry, &self.plan, &metadata.readout.masks)
            .map_err(|err| SubmitError::Device(DeviceError::Execution(err)))?;
        let source = rank.map_or(StepSource::Direct, |(inputs, ..)| StepSource::Rank(inputs));
        let router_probe = rank.and_then(|(inputs, ..)| inputs.router_probe.as_ref());
        let exchanges = rank.map(|(_, _, exchanges)| exchanges);
        let state_shapes = self
            .resolve_state_shapes(Some(StepStateSource::Direct(state)))
            .map_err(|e| SubmitError::Device(DeviceError::Execution(e)))?;
        let pin = self.resolve_and_pin_step_plan(
            &input,
            selection,
            source,
            state_shapes,
            router_probe,
            exchanges,
        )?;
        let step_generation = match rank {
            Some((_, generation, _)) => generation,
            None => {
                self.step_counter = self.step_counter.checked_add(1).expect("step generations exhausted");
                self.step_counter
            }
        };
        let outcome = self.submit_pinned(
            pin, &input, selection, state, &metadata.readout.masks, step_generation,
            source, cancel, dispatcher, wire,
        )?;
        self.router_captures = outcome.router_captures;
        Ok(DirectStepSubmission {
            mode: outcome.mode,
            step_generation,
            completion: outcome.completion,
            commits: outcome.commits,
            readout: outcome.readout,
            _device_selected_tokens: outcome.device_selected_tokens,
        })
    }

    /// Published execution and private trials use the same dispatch,
    /// reservations and completion owner. Only the caller of this function
    /// can attach the observed results to production state.
    #[allow(clippy::too_many_arguments)]
    fn submit_pinned(
        &mut self,
        pin: GenerationPin<CompiledRowPlan>,
        input: &StepUploadView<'_>,
        selection: AdmittedSelectionPlan,
        state: &StateBindings,
        masks: &[Arc<[u32]>],
        step_generation: u64,
        source: StepSource<'_>,
        cancel: Option<&StepCancellationToken>,
        dispatcher: Option<&mut dyn CollectiveEffectDispatcher>,
        wire: CollectivePrecisionPolicy,
    ) -> Result<StepExecutionOutcome, SubmitError> {
        execute_step_plan(
            self.device.backend(),
            &self.charges,
            self.ledgers.as_ref(),
            &self.geometry,
            &self.plan,
            pin,
            input,
            selection,
            StepStateSource::Direct(state),
            &self.rotary,
            &self.ngram_tables,
            &self.weights,
            &mut self.last_streamed_embedding_outcome,
            self.expert_bank.as_ref().map(|b| &b.bank),
            self.per_layer.as_ref(),
            masks,
            &self.waiter,
            step_generation,
            source,
            cancel,
            dispatcher,
            wire,
        )
    }

    /// The mesh coordinator drains these only after this rank's completion.
    pub(crate) fn take_router_captures(
        &mut self,
    ) -> Result<Vec<(usize, crate::mesh::RankRouterCapture)>, String> {
        let rank = self.plan.shard().map_or(0, |shard| shard.rank);
        self.router_captures
            .drain(..)
            .map(|capture| capture.read(rank))
            .collect()
    }

    /// Execute a single step directly from packed [`StepLaunchMetadata`] and
    /// [`StateBindings`], running the exact same async revalidation, graph
    /// execution, generation pinning, and selection packing path as
    /// [`DecoderProgram::submit`].
    pub fn execute_step(
        &mut self,
        metadata: &StepLaunchMetadata,
        state: &StateBindings,
    ) -> Result<DirectStepResult, SubmitError> {
        self.execute_step_with_cancel(metadata, state, None)
    }

    /// Execute a single step with an optional [`StepCancellationToken`].
    pub fn execute_step_with_cancel(
        &mut self,
        metadata: &StepLaunchMetadata,
        state: &StateBindings,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<DirectStepResult, SubmitError> {
        let result = self
            .submit_step_with_cancel(metadata, state, cancel)?
            .finish()?;
        self.last_streamed_embedding_outcome = None;
        Ok(result)
    }

    /// Fail-closed check whether `decoder` is supported by [`DecoderProgram`].
    pub fn supports_decoder(decoder: &Decoder) -> Result<ModelSupport, UnsupportedModel> {
        supports_decoder(decoder)
    }

    /// Fail-closed check whether `(decoder, plan)` is supported by [`DecoderProgram`].
    pub fn supports_target_plan(
        decoder: &Decoder,
        plan: &TargetProgramPlan,
    ) -> Result<ModelSupport, UnsupportedModel> {
        supports_target_plan(decoder, plan)
    }

    /// Choose arithmetic before initial admission. Once a family is
    /// serving, changing its precision requires an evaluated replacement.
    pub fn set_precision(&mut self, precision: PrecisionContract) -> Result<(), TargetReloadError> {
        if self.precision == precision {
            return Ok(());
        }
        if !self.registered_families.is_empty() || !self.source_overrides.is_empty() {
            return Err(TargetReloadError::Trial(
                "a live precision change requires trial_precision or a state reset".into(),
            ));
        }
        self.precision = precision;
        self.region_cache = FormedRegionCompileCache::new();
        self.history_windows.clear();
        Ok(())
    }

    /// An explicit capture opt-out also covers standalone trials without
    /// a state plan. Otherwise the admitted load owns the per-class choice.
    fn captures_target(&self, class: RowClass) -> bool {
        self.graph_captured && !self.released_graph_rows.contains(&class.rows())
            && self.state_plan.as_ref().is_none_or(|state| state.target_graph_capture(class.rows()))
    }

    fn resolve_state_shapes(
        &mut self,
        state: Option<StepStateSource<'_>>,
    ) -> Result<Option<Arc<bind::workload::StateShapes>>, String> {
        match state {
            Some(StepStateSource::Cached(cached)) => Ok(Some(Arc::clone(
                cached
                    .shapes
                    .get_or_init(|| {
                        bind::workload::StateShapes::observe(
                            StepStateSource::Cached(cached),
                            &self.plan,
                            &self.geometry,
                        )
                        .map(Arc::new)
                    })
                    .as_ref()
                    .map_err(Clone::clone)?,
            ))),
            Some(StepStateSource::Direct(actual)) => {
                if let Some((identity, shapes)) = &self.direct_state_shapes {
                    if identity.matches_bindings(actual) {
                        return Ok(Some(Arc::clone(shapes)));
                    }
                }
                let observed = Arc::new(bind::workload::StateShapes::observe(
                    StepStateSource::Direct(actual),
                    &self.plan,
                    &self.geometry,
                )?);
                self.direct_state_shapes = Some((
                    StateBackingIdentity::from_bindings(actual),
                    Arc::clone(&observed),
                ));
                Ok(Some(observed))
            }
            None => Ok(None),
        }
    }

    /// O(1) decode history-window fast check executed BEFORE constructing
    /// `TargetWorkload` / `BTreeMap`s / `CompiledPlanKey`.
    ///
    /// Returns a pinned [`GenerationPin<CompiledRowPlan>`] directly on a valid
    /// certified window hit (single `pin_current`, zero `BTreeMap` or `String`
    /// allocations). Returns `None` on any mismatch or non-decode workload so
    /// the caller falls through cleanly to `admitted_plan_key` +
    /// `ensure_compiled_plan`.
    fn try_pin_decode_history_window(
        &mut self,
        input: &StepUploadView<'_>,
        selection: AdmittedSelectionPlan,
        source: StepSource<'_>,
        state_shapes: Option<&Arc<bind::workload::StateShapes>>,
        has_router_probe: bool,
        exchanges: Option<&Arc<RankExchanges>>,
    ) -> Option<GenerationPin<CompiledRowPlan>> {
        if !self.source_overrides.is_empty()
            || self.device.is_qualification()
            || self.device.is_step_experiment()
            || !input.plan_key.row_class.is_decode()
            || self.history_windows.is_empty()
            || has_router_probe
            || source.overlay_count() > 0
        {
            return None;
        }
        let mode = if self.captures_target(input.plan_key.row_class)
            && self.device.backend() == seismic::BackendName::Cuda
        {
            RowDispatchMode::CudaGraphCaptured
        } else {
            RowDispatchMode::Direct
        };
        if bind::resolve_dispatch_rows(input.plan_key.row_class, input.actual_rows, mode).ok()? != 1
        {
            return None;
        }
        let experts = self.expert_bank.as_ref().map(|b| &b.shapes);
        let recurrent_slots = input.recurrent.slots();
        let domain_count = input.history_domains.len();
        let row_segments = input.row_class.segments();

        // Lazy-evaluate recurrent/short-conv visits at most once if a window needs them.
        let mut recurrent_visits_eval: Option<
            Option<seismic::measure::pricing::RecurrentScanVisits>,
        > = None;
        let mut short_conv_visits_eval: Option<
            Option<seismic::measure::pricing::RecurrentScanVisits>,
        > = None;

        let mut matched: Option<(&FamilyId, GenerationId)> = None;
        for window in self.history_windows.values() {
            if !window.fast_match_eligible {
                continue;
            }
            let ak = &window.anchor_key;
            if ak.step_key != input.plan_key
                || ak.selection_mode != selection.mode
                || ak.has_mask != selection.has_mask
                || ak.overlays != 0
                || !ak.router_probes.is_empty()
                || ak.precision != self.precision
            {
                continue;
            }
            let Some(aw) = ak.workload.as_ref() else {
                continue;
            };
            if aw.dispatch_rows != 1
                || aw.out_rows != selection.out_rows_count
                || aw.feature_rows != selection.feature_rows_count
                || aw.select_rows != selection.select_rows_count
                || aw.mask_count != input.mask_count
                || aw.has_mask != selection.has_mask
                || aw.recurrent_slots != recurrent_slots
                || !aw.overlay_rows.is_empty()
                || aw.visible_segments.len() != domain_count
            {
                continue;
            }
            let experts_match = match (&aw.experts, experts) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
                _ => false,
            };
            if !experts_match {
                continue;
            }
            let state_match = match (&aw.state, state_shapes) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
                _ => false,
            };
            if !state_match {
                continue;
            }
            if window.has_recurrent_scan_block {
                let actual = match &recurrent_visits_eval {
                    Some(v) => v,
                    None => {
                        let v = recurrent_split_scan_visits(&input.recurrent).ok()?;
                        recurrent_visits_eval.insert(v)
                    }
                };
                if actual != &window.expected_recurrent_visits {
                    continue;
                }
            }
            if window.has_short_conv_block {
                let actual = match &short_conv_visits_eval {
                    Some(v) => v,
                    None => {
                        let v = short_conv_scan_visits(&input.recurrent).ok()?;
                        short_conv_visits_eval.insert(v)
                    }
                };
                if actual != &window.expected_short_conv_visits {
                    continue;
                }
            }
            let mut domains_ok = true;
            for domain in 0..domain_count {
                let Ok((segments, traversal)) =
                    input.history_domains.geometry(domain, 1, row_segments)
                else {
                    domains_ok = false;
                    break;
                };
                if segments != aw.visible_segments[domain] {
                    domains_ok = false;
                    break;
                }
                if !window
                    .domain_bounds
                    .iter()
                    .filter(|(d, _)| *d == domain)
                    .all(|(_, bound)| bound.contains_traversal(&traversal))
                {
                    domains_ok = false;
                    break;
                }
            }
            if domains_ok {
                matched = Some((&window.family, window.certified_generation));
                break;
            }
        }
        let (family, certified_generation) = matched?;
        let active = self.generation_registry.pin_current(family).ok()?;
        if active.generation_id() != certified_generation {
            let stale = family.clone();
            drop(active);
            self.history_windows.remove(&stale);
            return None;
        }
        let captures = self.graph_captured
            && !self.released_graph_rows.contains(&input.plan_key.row_class.rows())
            && self
                .state_plan
                .as_ref()
                .is_none_or(|state| state.target_graph_capture(input.plan_key.row_class.rows()));
        if active.payload().projection.graph.is_graph_captured() != captures {
            return None;
        }
        if let Some(shared) = exchanges {
            let matched_comm = active
                .payload()
                .rank_exchanges
                .as_ref()
                .is_some_and(|old| Arc::ptr_eq(old, shared) || old == shared);
            if !matched_comm {
                drop(active);
                self.evict_rows(|rows| rows == input.plan_key.row_class.rows());
                return None;
            }
        } else if active.payload().rank_exchanges.is_some() {
            return None;
        }
        seismic::host_trace::event("row_plan", "window_hit", || family.0.clone());
        self.record_row_class_lru(input.plan_key.row_class);
        Some(active)
    }

    /// Single-owner step plan resolution: tries the O(1) decode history-window
    /// fast path first, falling back to `admitted_plan_key` +
    /// `ensure_compiled_plan` + `pin_current` on any miss.
    fn resolve_and_pin_step_plan(
        &mut self,
        input: &StepUploadView<'_>,
        selection: AdmittedSelectionPlan,
        source: StepSource<'_>,
        state_shapes: Option<Arc<bind::workload::StateShapes>>,
        router_probe: Option<&crate::mesh::RouterProbeConfig>,
        exchanges: Option<&Arc<RankExchanges>>,
    ) -> Result<GenerationPin<CompiledRowPlan>, SubmitError> {
        if let Some(pin) = self.try_pin_decode_history_window(
            input,
            selection,
            source,
            state_shapes.as_ref(),
            router_probe.is_some(),
            exchanges,
        ) {
            return Ok(pin);
        }
        let mut key = if self.device.is_qualification() {
            let mut key = CompiledPlanKey::admitted_qualification(input, selection, &self.precision);
            key.overlays = source.overlay_count();
            key
        } else {
            let mode = if self.captures_target(input.plan_key.row_class)
                && self.device.backend() == seismic::BackendName::Cuda
            {
                RowDispatchMode::CudaGraphCaptured
            } else {
                RowDispatchMode::Direct
            };
            CompiledPlanKey::admitted_observed_with_shapes(
                input,
                selection,
                source,
                &self.plan,
                self.expert_bank.as_ref().map(|b| Arc::clone(&b.shapes)),
                state_shapes,
                mode,
                &self.precision,
                self.device.is_step_experiment(),
            )
            .map_err(|e| SubmitError::Device(DeviceError::Execution(e)))?
        };
        if let Some(config) = router_probe {
            key.router_probes = builder::RouterProbePlan::for_step(&self.plan, config);
        }
        let family = self.ensure_compiled_plan(&key, exchanges)?;
        self.generation_registry
            .pin_current(&family)
            .map_err(|err| SubmitError::Device(DeviceError::Execution(err.to_string())))
    }

    fn admitted_plan_key(
        &self,
        input: &StepUploadView<'_>,
        selection: AdmittedSelectionPlan,
        source: StepSource<'_>,
        state: Option<StepStateSource<'_>>,
        precision: &PrecisionContract,
    ) -> Result<CompiledPlanKey, String> {
        // Qualification admits a dynamic legality witness, never an optimized
        // selection. Keep that separate opening's bind-once behavior.
        if self.device.is_qualification() {
            let mut key = CompiledPlanKey::admitted_qualification(input, selection, precision);
            key.overlays = source.overlay_count();
            return Ok(key);
        }
        let mode = if self.captures_target(input.plan_key.row_class)
            && self.device.backend() == seismic::BackendName::Cuda
        {
            RowDispatchMode::CudaGraphCaptured
        } else {
            RowDispatchMode::Direct
        };
        CompiledPlanKey::admitted_observed(
            input,
            selection,
            source,
            &self.geometry,
            &self.plan,
            self.expert_bank.as_ref().map(|b| Arc::clone(&b.shapes)),
            state,
            mode,
            precision,
            self.device.is_step_experiment(),
        )
    }

    fn default_compiled_key(&self, row_class: RowClass, demand: Demand) -> CompiledPlanKey {
        CompiledPlanKey::unmasked(&self.plan, StepPlanKey::new(row_class, demand), &self.precision)
    }

    // Stable while a generation stays installed. Invocation traces supply
    // their own traversal, even if an earlier length selected this graph.
    fn binding_label(&self, key: &CompiledPlanKey) -> String {
        let row_desc = match key.step_key.row_class {
            RowClass::Decode { segments } => format!("decode_s{segments}"),
            RowClass::Verify { rows, segments } => format!("verify_r{rows}_s{segments}"),
            RowClass::Prefill { rows, segments } => format!("prefill_r{rows}_s{segments}"),
        };
        // Precision belongs to the generation. A stateless change replaces
        // this same logical family and retires its old pins in one receipt.
        let mut family = format!(
            "target:{row_desc}:d{:x}:sel_{}:mask_{}",
            key.step_key.demand_bits,
            key.selection_mode.as_str(),
            key.has_mask,
        );
        if let Some(shard) = self.plan.shard() {
            family.push_str(&format!(":rank_{}", shard.rank));
        }
        if key.overlays != 0 {
            family.push_str(&format!(":overlays_{}", key.overlays));
        }
        if !key.router_probes.is_empty() {
            family.push_str(":probes_");
            family.extend(key.router_probes.iter().map(builder::RouterProbePlan::tag));
        }
        if let Some(workload) = &key.workload {
            use std::fmt::Write;
            write!(family, ":dispatch_{}_out_{}_selected_{}_masks_{}_slots_{}",
                workload.dispatch_rows, workload.out_rows, workload.select_rows,
                workload.mask_count, workload.recurrent_slots,
            ).unwrap();
            for rows in &workload.overlay_rows {
                write!(family, ":overlay_{rows}").unwrap();
            }
            for segments in &workload.visible_segments {
                write!(family, ":segments_{segments}").unwrap();
            }
            if let Some(experts) = &workload.experts {
                write!(family, ":experts_{:02x?}", experts.digest()).unwrap();
            }
            if let Some(state) = &workload.state {
                write!(family, ":state_{:02x?}", state.digest()).unwrap();
            }
            if matches!(workload.history, HistoryInput::Runtime) {
                family.push_str(":kv_runtime_unpriced");
            }
        }
        family
    }

    fn family_id_for_key(&self, key: &CompiledPlanKey) -> FamilyId {
        let mut family = self.binding_label(key);
        if let Some(HistoryInput::Observed(tokens)) = key.workload.as_ref().map(|w| &w.history) {
            if !tokens.is_empty() {
                use sha2::{Digest, Sha256};
                use std::fmt::Write;
                let mut visited = Sha256::new().chain_update(b"seismic.target.history");
                for (block, history) in tokens {
                    visited.update((*block as u64).to_le_bytes());
                    visited.update(history.digest());
                }
                write!(family, ":kv_{:02x?}", visited.finalize()).unwrap();
            }
        }
        if let Some(ScanVisitsInput::Observed(visits)) =
            key.workload.as_ref().map(|w| &w.scan_visits)
        {
            if !visits.is_empty() {
                use sha2::{Digest, Sha256};
                use std::fmt::Write;
                let mut scanned = Sha256::new().chain_update(b"seismic.target.scan_visits");
                for (block, v) in visits {
                    scanned.update((*block as u64).to_le_bytes());
                    scanned.update(v.digest());
                }
                write!(family, ":scan_{:02x?}", scanned.finalize()).unwrap();
            }
        }
        FamilyId::new(family)
    }

    /// Return all currently registered compiled plan keys for `(row_class, demand)`
    /// at the active precision in deterministic order (default key first if present,
    /// followed by remaining `(selection_mode, has_mask)` variants sorted ascending).
    fn registered_keys_for_row_class(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Vec<CompiledPlanKey> {
        let default_key = self.default_compiled_key(row_class, demand);
        let step_key = default_key.step_key;
        let mut keys: Vec<CompiledPlanKey> = self
            .registered_families
            .keys()
            .filter(|k| k.step_key == step_key && k.precision == self.precision)
            .cloned()
            .collect();
        keys.sort_by_key(|k| {
            (
                *k != default_key,
                k.selection_mode,
                k.has_mask,
                k.overlays,
                k.router_probes.clone(),
                k.workload.clone(),
            )
        });
        keys
    }

    fn family_for(&self, row_class: RowClass, demand: Demand) -> Option<FamilyId> {
        let default_key = self.default_compiled_key(row_class, demand);
        if let Some(f) = self.registered_families.get(&default_key) {
            return Some(f.clone());
        }
        self.registered_keys_for_row_class(row_class, demand)
            .first()
            .and_then(|k| self.registered_families.get(k))
            .cloned()
    }

    fn compiled_plan_for(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Option<GenerationPin<CompiledRowPlan>> {
        let family = self.family_for(row_class, demand)?;
        self.generation_registry.pin_current(&family).ok()
    }

    /// Stable family identifier for this step.
    pub fn family_id_for(&self, row_class: RowClass, demand: Demand) -> FamilyId {
        let key = self.default_compiled_key(row_class, demand);
        self.family_id_for_key(&key)
    }

    /// Currently active [`GenerationId`] for `(row_class, demand)`, if compiled.
    pub fn active_generation_id(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Option<GenerationId> {
        let family = self.family_for(row_class, demand)?;
        self.generation_registry.active_generation_id(&family).ok()
    }

    /// Currently active `(selection_mode, has_mask, GenerationId)` entries for
    /// every registered variant of `(row_class, demand)` at the active precision.
    pub fn active_variant_generations(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Vec<(SelectionMode, bool, GenerationId)> {
        self.registered_keys_for_row_class(row_class, demand)
            .into_iter()
            .filter_map(|k| {
                let family = self.registered_families.get(&k)?;
                let gen_id = self.generation_registry.active_generation_id(family).ok()?;
                Some((k.selection_mode, k.has_mask, gen_id))
            })
            .collect()
    }

    /// Deterministic SHA-256 compiled code digest for the currently active
    /// generation of `(row_class, demand)`, if compiled.
    pub fn compiled_code_digest_for(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Option<[u8; 32]> {
        self.compiled_plan_for(row_class, demand)
            .map(|pin| pin.payload().compiled_code_digest())
    }

    /// Currently active [`BindingCompatibilityKey`] for `(row_class, demand)`, if compiled.
    pub fn active_compatibility_key(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Option<BindingCompatibilityKey> {
        let family = self.family_for(row_class, demand)?;
        self.generation_registry.active_compatibility_key(&family).ok()
    }

    fn compile_candidate_for_key(
        &mut self,
        key: &CompiledPlanKey,
        resources: Option<Arc<dyn std::any::Any + Send + Sync>>,
        exchanges: Option<&Arc<RankExchanges>>,
        cache: &mut FormedRegionCompileCache,
    ) -> Result<CandidateGeneration<CompiledRowPlan>, StepBuildError> {
        if !self.source_overrides.is_empty() && !self.registered_families.contains_key(key) {
            return Err(StepGraphError::DispatchFailed(
                "the replacement source has no admitted trial for this step variant".into(),
            ).into());
        }
        let row_plan = self.form_row_plan(key, &self.source_overrides, exchanges, cache)?;
        Ok(self.candidate(key, row_plan, resources))
    }

    fn candidate(
        &mut self,
        key: &CompiledPlanKey,
        row_plan: CompiledRowPlan,
        resources: Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) -> CandidateGeneration<CompiledRowPlan> {
        let compat_key = self.binding_compatibility_key_for_plan(key, &row_plan);
        let graph_digest = GraphCompatDigest(row_plan.code_digest);
        let cand_id = CandidateId(self.next_candidate_id);
        self.next_candidate_id = self.next_candidate_id.checked_add(1).expect("candidate IDs exhausted");
        let mut candidate =
            CandidateGeneration::new(cand_id, compat_key, graph_digest, Arc::new(row_plan));
        if let Some(res) = resources {
            candidate = candidate.with_resources(res);
        }
        candidate
    }

    /// Compile a fresh [`CandidateGeneration`] for `(row_class, demand)` without
    /// publishing it into [`GenerationRegistry`].
    pub fn compile_candidate_row_class(
        &mut self,
        row_class: RowClass,
        demand: Demand,
        resources: Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) -> Result<CandidateGeneration<CompiledRowPlan>, StepBuildError> {
        // The first active family can be a conditioned entry even when
        // no unconditioned launch of this shape has been compiled.
        let key = self.registered_keys_for_row_class(row_class, demand)
            .into_iter()
            .next()
            .unwrap_or_else(|| self.default_compiled_key(row_class, demand));
        self.compile_candidate_for_key(&key, resources, None, &mut FormedRegionCompileCache::new())
    }

    /// Atomically publish a [`CandidateGeneration`] for `(row_class, demand)`
    /// in [`GenerationRegistry`]. Fails closed with [`TargetReloadError`] if the
    /// primary candidate or any dependent variant fails compilation, compatibility
    /// validation, or atomic publication — leaving ZERO variants published and all
    /// previously active generations live.
    ///
    /// When additional dependent variants (such as `has_mask = true` or alternative
    /// `selection_mode` plans for the same `(row_class, demand)`) are registered,
    /// they are compiled and published atomically together with the primary
    /// family via [`GenerationRegistry::publish_atomic_group`].
    pub fn publish_candidate_row_class(
        &mut self,
        row_class: RowClass,
        demand: Demand,
        candidate: CandidateGeneration<CompiledRowPlan>,
    ) -> Result<PublishReceipt, TargetReloadError> {
        let primary_key = self.default_compiled_key(row_class, demand);
        let primary_family = self
            .registered_families
            .get(&primary_key)
            .cloned()
            .or_else(|| self.family_for(row_class, demand))
            .unwrap_or_else(|| self.family_id_for_key(&primary_key));
        let dependent_keys: Vec<CompiledPlanKey> = self
            .registered_keys_for_row_class(row_class, demand)
            .into_iter()
            .filter(|k| {
                self.registered_families
                    .get(k)
                    .is_some_and(|f| *f != primary_family)
            })
            .collect();

        // An externally supplied candidate must reproduce the admitted code
        // and contracts. A replacement needs private evidence from trial_reload.
        self.require_admitted_replacement(&primary_family, &candidate)?;
        // Phase 1: Compile ALL dependent variants before staging or publishing ANY variant.
        let mut variants = Vec::with_capacity(1 + dependent_keys.len());
        let resources = candidate.resources.clone();
        variants.push((primary_family, candidate));
        let mut cache = FormedRegionCompileCache::new();
        for dep_key in dependent_keys {
            let dep_cand = self.compile_candidate_for_key(&dep_key, resources.clone(), None, &mut cache)?;
            let dep_family = self.registered_families[&dep_key].clone();
            self.require_admitted_replacement(&dep_family, &dep_cand)?;
            variants.push((dep_family, dep_cand));
        }

        // Phase 2 & 3: Validate all variants and commit them atomically under one write lock.
        self.generation_registry.publish_atomic_group(variants)
            .map_err(TargetReloadError::from)
    }

    /// Hot-reload `(row_class, demand)` in place by compiling fresh executable
    /// generations for every registered variant (including `has_mask` /
    /// `selection_mode` variants) and atomically publishing them in
    /// [`GenerationRegistry`] while keeping resident KV/recurrent state intact
    /// and any in-flight [`PinnedStepCompletion`]s alive until drained.
    pub fn hot_reload_row_class(
        &mut self,
        row_class: RowClass,
        demand: Demand,
        resources: Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) -> Result<PublishReceipt, TargetReloadError> {
        Self::reload_group(&mut [(self, demand)], row_class, None, resources)
    }

    /// Each rank's local family names share one publication lock. Attach
    /// before any rank compiles or admits its first step.
    pub(crate) fn bind_rank_registry(
        &mut self,
        registry: Arc<GenerationRegistry<CompiledRowPlan>>,
    ) {
        assert!(self.registered_families.is_empty());
        self.generation_registry = registry;
    }

    /// Compile every affected variant before changing any live family. A
    /// peer may be cold after independent pressure eviction. Its initial
    /// generation and all replacements become visible under the same lock.
    pub(crate) fn reload_group(
        programs: &mut [(&mut Self, Demand)],
        row_class: RowClass,
        exchanges: Option<&Arc<RankExchanges>>,
        resources: Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) -> Result<PublishReceipt, TargetReloadError> {
        let registry = Arc::clone(&programs[0].0.generation_registry);
        let mut candidates = Vec::new();
        let mut registrations = Vec::new();
        for (index, (program, demand)) in programs.iter_mut().enumerate() {
            assert!(Arc::ptr_eq(&registry, &program.generation_registry));
            let mut keys = program.registered_keys_for_row_class(row_class, *demand);
            if keys.is_empty() {
                keys.push(program.default_compiled_key(row_class, *demand));
            }
            // Neither provisional routes nor their artifacts reach the serving
            // cache. Only an installed generation (or its pin) owns this binding.
            let mut cache = FormedRegionCompileCache::new();
            for key in keys {
                let candidate = program.compile_candidate_for_key(
                    &key, resources.clone(), exchanges, &mut cache,
                )?;
                let family = program.family_id_for_key(&key);
                if !program.registered_families.contains_key(&key) {
                    registrations.push((index, key, family.clone()));
                } else {
                    program.require_admitted_replacement(&family, &candidate)?;
                }
                candidates.push((family, candidate));
            }
        }
        let receipt = registry.install_atomic_group(candidates)?;
        for (index, key, family) in registrations {
            let program = &mut *programs[index].0;
            program.prepare_row_class_slot(row_class);
            program.registered_families.insert(key, family);
            program.record_row_class_lru(row_class);
        }
        Ok(receipt)
    }

    /// Active row count (`M`) bound into the cached [`BoundStepTemplate`] for
    /// `(row_class, demand)` on its most recent step (`None` before first step).
    pub fn last_dispatch_rows(&self, row_class: RowClass, demand: Demand) -> Option<usize> {
        self.compiled_plan_for(row_class, demand).and_then(|pin| {
            let rt = pin
                .payload()
                .runtime
                .lock()
                .expect("compiled row plan runtime lock");
            rt.slots[rt.last_slot]
                .as_ref()
                .and_then(|slot| slot.template.as_ref())
                .map(|tpl| tpl.dispatch_rows())
        })
    }

    /// Number of times the bind-once [`BoundStepTemplate`] has been built for
    /// `(row_class, demand)`. Steady-state steps reuse the cached template with
    /// zero additional builds.
    pub fn template_build_count(&self, row_class: RowClass, demand: Demand) -> u64 {
        self.compiled_plan_for(row_class, demand).map_or(0, |pin| {
            pin.payload()
                .runtime
                .lock()
                .expect("compiled row plan runtime lock")
                .template_builds
        })
    }

    /// Monotonic count of `StateStore` backing-identity rebinds observed by
    /// [`DecoderProgram::submit`].
    pub fn state_binding_generation(&self) -> u64 {
        self.state_generation
    }

    /// Enable or disable `CapturedReplay` mode for newly compiled row-class plans.
    pub fn set_graph_captured(&mut self, captured: bool) {
        self.graph_captured = captured;
    }

    /// Eagerly build and compile the [`seismic::kernel::ComposedStepGraph`] for `(row_class, demand)`,
    /// returning its deterministic [`GraphCompatDigest`].
    pub fn precompile_row_class(
        &mut self,
        row_class: RowClass,
        demand: Demand,
    ) -> Result<GraphCompatDigest, TargetProgramError> {
        let key = self.default_compiled_key(row_class, demand);
        let family = self.ensure_compiled_plan(&key, None)?;
        let pin = self
            .generation_registry
            .pin_current(&family)
            .expect("registered family must have active generation");
        Ok(pin.graph_compat_digest())
    }

    /// Number of distinct `(RowClass, Demand, SelectionMode)` plans currently compiled.
    pub fn compiled_plan_count(&self) -> usize {
        self.registered_families.len()
    }

    /// Look up the [`GraphCompatDigest`] for an already compiled `(row_class, demand)`.
    pub fn graph_compat_digest_for(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Option<GraphCompatDigest> {
        self.compiled_plan_for(row_class, demand)
            .map(|pin| pin.graph_compat_digest())
    }

    /// Number of partitioned regions (`StepLaunchNode`s) in the compiled plan for
    /// `(row_class, demand)`.
    pub fn step_region_count(&self, row_class: RowClass, demand: Demand) -> Option<usize> {
        self.compiled_plan_for(row_class, demand)
            .map(|pin| pin.payload().fused_plan.region_plan().regions.len())
    }

    /// Number of logical unfused operators before Option C region partitioning.
    pub fn step_unfused_operator_count(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Option<usize> {
        self.compiled_plan_for(row_class, demand)
            .map(|pin| pin.payload().fused_plan.unfused_operator_count())
    }

    /// Actual total `StepNode::Kernel` launches across all formed regions in the
    /// compiled plan for `(row_class, demand)`.
    pub fn step_kernel_launch_count(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Option<usize> {
        self.compiled_plan_for(row_class, demand)
            .map(|pin| pin.payload().fused_plan.region_plan().kernel_launch_count())
    }

    /// Exact singleton-cut baseline `StepNode::Kernel` count summed across the
    /// identical unfused operators (computed on-demand for tests only; production
    /// steps never query singleton formations for fused regions).
    pub fn step_singleton_baseline_kernel_launch_count(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Option<usize> {
        let pin = self.compiled_plan_for(row_class, demand)?;
        let compiled = pin.payload();
        let device = self.device.device_spec().ok()?;
        let mut total = 0usize;
        let plan = compiled.fused_plan.region_plan();
        for region in &plan.partition_plan().regions {
            if region.node_indices.len() == 1 {
                total += plan.regions[region.region_idx].kernel_launch_count();
            } else {
                for &orig_idx in &region.node_indices {
                    let kernel = compiled.singleton_entries().nth(orig_idx)?;
                    total += usize::try_from(kernel.launch_count(&device).ok()?).ok()?;
                }
            }
        }
        Some(total)
    }

    /// Number of charged scratch `Tensor` backings eliminated by Option C region
    /// fusion for `(row_class, demand)`.
    pub fn step_elided_scratch_backing_count(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Option<usize> {
        self.compiled_plan_for(row_class, demand)
            .map(|pin| pin.payload().elided_scratch.len())
    }

    /// Region compile-cache `(hits, misses)` for `(row_class, demand)`.
    pub fn step_region_cache_stats(
        &self,
        row_class: RowClass,
        demand: Demand,
    ) -> Option<(usize, usize)> {
        self.compiled_plan_for(row_class, demand).map(|pin| {
            let compiled = pin.payload();
            (
                compiled.fused_plan.region_plan().cache_hits(),
                compiled.fused_plan.region_plan().cache_misses(),
            )
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn device_id(&self) -> DeviceId {
        self.device_id
    }

    pub fn geometry(&self) -> &Decoder {
        &self.geometry
    }

    pub fn plan(&self) -> &TargetProgramPlan {
        &self.plan
    }

    pub fn state_plan(&self) -> Option<&StateResourcePlan> {
        self.state_plan.as_ref()
    }

    pub fn support(&self) -> &ModelSupport {
        &self.support
    }

    pub fn weights(&self) -> &TargetWeights {
        &self.weights
    }

    pub fn charges(&self) -> &seismic::Charges {
        &self.charges
    }

    fn binding_compatibility_key_for_plan(
        &self,
        key: &CompiledPlanKey,
        row_plan: &CompiledRowPlan,
    ) -> BindingCompatibilityKey {
        let mut ports = Vec::new();
        let mut next_slot = 0usize;
        let mut push_port = |mut port: ExternalPortAbi| {
            port.slot = next_slot;
            next_slot += 1;
            ports.push(port);
        };

        // 1. Embedding weights port derived directly from the live resident/streamed tensor.
        let emb_mode = if self.weights.embedding_table.is_streamed() {
            "streamed"
        } else {
            "whole"
        };
        let mut emb_port = port_from_tensor(
            0,
            "embedding_weights",
            PortAccess::Read,
            self.weights.embedding.values.tensor(),
            Some(emb_mode),
            None,
            None,
        );
        emb_port.min_bytes = emb_port.min_bytes.max(self.weights.embedding.total_bytes());
        push_port(emb_port);

        // 2. Step input tokens and coordinates derived directly from the compiled
        //    plan's allocated device scratch tensors.
        {
            let rt = row_plan
                .runtime
                .lock()
                .expect("compiled row plan runtime lock");
            let row_class_tag = format!(
                "{}_r{}_s{}",
                key.step_key.row_class.label(),
                key.step_key.row_class.rows(),
                key.step_key.row_class.segments()
            );
            let slot0_scratch = &rt.slots[0]
                .as_ref()
                .expect("compiled row plan slot 0 allocated at compile time")
                .scratch;
            push_port(port_from_tensor(
                0,
                "input_tokens",
                PortAccess::Read,
                slot0_scratch.tokens_tensor(),
                Some(&row_class_tag),
                None,
                None,
            ));
            push_port(port_from_tensor(
                0,
                "input_coordinates",
                PortAccess::Read,
                slot0_scratch.coordinates_tensor(),
                Some(&row_class_tag),
                None,
                None,
            ));
        }

        // 3. Readout weights and demand-scoped output ports derived directly from
        //    the compiled graph layout (`row_plan.projection.layout`) and canonical tensor layouts.
        let act_elem = match self.geometry.activation_dtype {
            magnitude_family_contracts::ActivationDType::F16 => seismic::Element::f16(),
            magnitude_family_contracts::ActivationDType::BF16 => seismic::Element::bf16(),
        };
        if row_plan.projection.layout.readout_node.is_some() {
            match &self.weights.output {
                OutputWeights::Packed(w) => {
                    let mut p = port_from_tensor(
                        0,
                        "output_weights",
                        PortAccess::Read,
                        w.values.tensor(),
                        Some("packed"),
                        None,
                        None,
                    );
                    p.min_bytes = p.min_bytes.max(w.total_bytes());
                    push_port(p);
                }
                OutputWeights::Progressive {
                    top,
                    next,
                    rest,
                    scales,
                    radius,
                } => {
                    let total = top
                        .total_bytes()
                        .saturating_add(next.total_bytes())
                        .saturating_add(rest.total_bytes())
                        .saturating_add(scales.total_bytes())
                        .saturating_add(radius.total_bytes());
                    let mut p = port_from_tensor(
                        0,
                        "output_weights",
                        PortAccess::Read,
                        top.values.tensor(),
                        Some("progressive"),
                        None,
                        None,
                    );
                    p.min_bytes = p.min_bytes.max(total);
                    push_port(p);
                }
            }
        }
        bind::output_abi(&self.geometry, &self.plan, self.state_plan.as_ref(), key, &mut push_port);

        // 4. Persistent resident-state contracts derived directly from the actual
        //    state-producing operators (`self.geometry.blocks` + `self.plan.blocks()`)
        //    and real `SlabLayout` (`self.state_plan` or exact `SlabLayout::for_regions`).
        let mut states = BTreeMap::new();
        let mut kv_sem_parts: Vec<Vec<u8>> = Vec::new();
        let mut kv_regions: Vec<seismic::SlabRegion> = Vec::new();
        let mut kv_repr_tags: Vec<String> = Vec::new();
        let mut kv_elem_bytes: u32 = 0;

        let mut sc_sem_parts: Vec<Vec<u8>> = Vec::new();
        let mut rec_sem_parts: Vec<Vec<u8>> = Vec::new();

        for (idx, block_plan) in self.plan.blocks().iter().enumerate() {
            let geom_block = self.geometry.blocks.get(idx);
            match block_plan.mixer() {
                crate::MixerProgramSlot::Attention(attn) => {
                    let key_codec_tag = canonical_codec_tag(attn.history.key);
                    let val_codec_tag = match attn.history.value {
                        magnitude_state::HistoryValue::Own { codec, width } => {
                            format!("own:{}:w{width}", canonical_codec_tag(codec))
                        }
                        magnitude_state::HistoryValue::Key => "shared_key".to_owned(),
                        magnitude_state::HistoryValue::None => "none".to_owned(),
                    };
                    let codec_pair = format!("{key_codec_tag}/{val_codec_tag}");
                    if !kv_repr_tags.contains(&codec_pair) {
                        kv_repr_tags.push(codec_pair);
                    }
                    let key_elem = codec_primary_element(attn.history.key);
                    kv_elem_bytes = kv_elem_bytes.max(element_storage_bytes(key_elem));
                    kv_regions.push(seismic::SlabRegion {
                        element: key_elem,
                        row_shape: vec![attn.shape.widths.kv_heads, attn.shape.widths.width],
                    });
                    if let magnitude_state::HistoryValue::Own { codec, width } = attn.history.value
                    {
                        let val_elem = codec_primary_element(codec);
                        kv_elem_bytes = kv_elem_bytes.max(element_storage_bytes(val_elem));
                        kv_regions.push(seismic::SlabRegion {
                            element: val_elem,
                            row_shape: vec![attn.shape.widths.kv_heads, width as u64],
                        });
                    }

                    // Hash canonical KV producer semantics (RoPE base/theta/layout/scaling,
                    // head norm/rounding, attention scale, history source, and KV codec).
                    let mut entry = Vec::new();
                    entry.extend_from_slice(&(idx as u64).to_le_bytes());
                    entry.extend_from_slice(&attn.shape.widths.kv_heads.to_le_bytes());
                    entry.extend_from_slice(&attn.shape.widths.width.to_le_bytes());
                    entry.extend_from_slice(&attn.shape.widths.rotary_pairs.to_le_bytes());
                    entry.extend_from_slice(key_codec_tag.as_bytes());
                    entry.push(b'|');
                    entry.extend_from_slice(val_codec_tag.as_bytes());
                    if let Some(gb) = geom_block {
                        for sub in &gb.sublayers {
                            if let magnitude_family_contracts::Operator::Attention(op) = &sub.op {
                                entry.extend_from_slice(&op.heads.to_le_bytes());
                                entry.extend_from_slice(&op.scale.to_bits().to_le_bytes());
                                if let Ok(rot) = serde_json::to_vec(&op.rotary) {
                                    entry.extend_from_slice(&rot);
                                }
                                if let Ok(hist) = serde_json::to_vec(&op.history) {
                                    entry.extend_from_slice(&hist);
                                }
                                if let Ok(media) = serde_json::to_vec(&op.media_rows) {
                                    entry.extend_from_slice(&media);
                                }
                                if let Ok(sinks) = serde_json::to_vec(&op.sinks) {
                                    entry.extend_from_slice(&sinks);
                                }
                            }
                        }
                    }
                    kv_sem_parts.push(entry);
                }
                crate::MixerProgramSlot::ShortConv(sc) => {
                    let mut entry = Vec::new();
                    entry.extend_from_slice(&(idx as u64).to_le_bytes());
                    entry.extend_from_slice(&sc.shape.channels.to_le_bytes());
                    entry.extend_from_slice(&sc.shape.convolution_width.to_le_bytes());
                    entry.extend_from_slice(act_elem.name().as_bytes());
                    sc_sem_parts.push(entry);
                }
                crate::MixerProgramSlot::Recurrent(rec) => {
                    let mut entry = Vec::new();
                    entry.extend_from_slice(&(idx as u64).to_le_bytes());
                    if let Some(gb) = geom_block {
                        for sub in &gb.sublayers {
                            if let magnitude_family_contracts::Operator::GatedDelta(gd) = &sub.op {
                                entry.extend_from_slice(&gd.convolution_width.to_le_bytes());
                                entry.extend_from_slice(&gd.key_heads.to_le_bytes());
                                entry.extend_from_slice(&gd.value_heads.to_le_bytes());
                                entry.extend_from_slice(&gd.width.to_le_bytes());
                                entry.extend_from_slice(&gd.key_norm_epsilon.to_bits().to_le_bytes());
                                if let Ok(hm) = serde_json::to_vec(&gd.head_mapping) {
                                    entry.extend_from_slice(&hm);
                                }
                                if let Ok(dec) = serde_json::to_vec(&gd.decay) {
                                    entry.extend_from_slice(&dec);
                                }
                            }
                        }
                    }
                    entry.extend_from_slice(&rec.key_heads.to_le_bytes());
                    entry.extend_from_slice(&rec.value_heads.to_le_bytes());
                    entry.extend_from_slice(&rec.width.to_le_bytes());
                    entry.extend_from_slice(&rec.convolution_width.to_le_bytes());
                    rec_sem_parts.push(entry);
                }
                crate::MixerProgramSlot::StateSpace(ss) => {
                    let s = &ss.shape;
                    let mut entry = Vec::new();
                    entry.extend_from_slice(&(idx as u64).to_le_bytes());
                    entry.extend_from_slice(&s.heads.to_le_bytes());
                    entry.extend_from_slice(&s.head_width.to_le_bytes());
                    entry.extend_from_slice(&s.state.to_le_bytes());
                    entry.extend_from_slice(&s.groups.to_le_bytes());
                    entry.extend_from_slice(&s.convolution_width.to_le_bytes());
                    entry.extend_from_slice(&s.norm_heads.to_le_bytes());
                    if let Some(gb) = geom_block {
                        for sub in &gb.sublayers {
                            if let magnitude_family_contracts::Operator::StateSpace(op) = &sub.op {
                                entry.extend_from_slice(&op.norm.epsilon.to_bits().to_le_bytes());
                            }
                        }
                    }
                    rec_sem_parts.push(entry);
                }
            }
            if let Some(ngram) = block_plan.ngram() {
                // N-gram token history and optional convolution share the
                // recurrent bank. Include both in the same state contract.
                let mut entry = b"ngram".to_vec();
                entry.extend_from_slice(&(idx as u64).to_le_bytes());
                entry.extend_from_slice(&ngram.rule.context.to_le_bytes());
                if let Some(conv) = ngram.convolution {
                    entry.extend_from_slice(&conv.kernel.to_le_bytes());
                    entry.extend_from_slice(&conv.dilation.to_le_bytes());
                }
                rec_sem_parts.push(entry);
            }
        }

        if self.support.has_attention && !kv_regions.is_empty() {
            let mut sem_slices: Vec<&[u8]> = Vec::with_capacity(kv_sem_parts.len() + 3);
            sem_slices.push(&row_plan.state_producers[&StateRole::KvCache]);
            let hidden_le = self.geometry.hidden.to_le_bytes();
            let blocks_le = (self.geometry.blocks.len() as u64).to_le_bytes();
            sem_slices.push(&hidden_le);
            sem_slices.push(&blocks_le);
            for p in &kv_sem_parts {
                sem_slices.push(p.as_slice());
            }
            let sem = state_semantics_digest("target_kv", &sem_slices);
            let (min_bytes, align_bytes, layout_tag) =
                derive_kv_slab_contract(self.state_plan.as_ref(), &kv_regions);
            let repr_tag = kv_repr_tags.join("+");
            let elem_bytes = kv_elem_bytes.max(1);
            states.insert(
                StateRole::KvCache,
                StateRegionContract {
                    role: StateRole::KvCache,
                    repr_tag: repr_tag.clone(),
                    layout_tag: layout_tag.clone(),
                    semantics_digest: sem,
                    elem_bytes,
                    align_bytes,
                    min_bytes,
                    alias_group: Some(1),
                    exact_state: true,
                },
            );
            push_port(ExternalPortAbi {
                slot: 0,
                name: "kv_cache".to_owned(),
                access: PortAccess::ReadWrite,
                repr_tag,
                layout_tag,
                elem_bytes,
                align_bytes,
                min_bytes,
                alias_group: Some(1),
                state_role: Some(StateRole::KvCache),
            });
        }

        // Short convolution and recurrent operators update distinct components
        // of one physical bank. Use its actual component order, activation
        // precision and speculative tape length for both resident roles.
        if self.support.has_short_conv || !rec_sem_parts.is_empty() {
            let (regions, bank_semantics) =
                recurrent_bank_contract(&self.geometry, self.state_plan.as_ref());
            let (min_bytes, align_bytes, layout_tag) =
                derive_bank_slab_contract(self.state_plan.as_ref(), &regions);
            let elem_bytes = regions.iter().map(|r| element_storage_bytes(r.element))
                .max().expect("a recurrent bank contains at least one component");
            let repr_tag = regions.iter().map(|r| r.element.name()).collect::<Vec<_>>().join("+");
            let hidden_le = self.geometry.hidden.to_le_bytes();
            let blocks_le = (self.geometry.blocks.len() as u64).to_le_bytes();
            for (role, domain, name, parts) in [
                (StateRole::ShortConv, "target_short_conv", "short_conv_state", sc_sem_parts),
                (StateRole::Recurrent, "target_recurrent", "recurrent_state", rec_sem_parts),
            ] {
                if parts.is_empty() && !(role == StateRole::ShortConv && self.support.has_short_conv) {
                    continue;
                }
                let mut sem_slices: Vec<&[u8]> = vec![
                    &row_plan.state_producers[&role], &hidden_le, &blocks_le,
                ];
                sem_slices.extend(bank_semantics.iter().chain(&parts).map(Vec::as_slice));
                states.insert(role.clone(), StateRegionContract {
                    role: role.clone(),
                    repr_tag: repr_tag.clone(),
                    layout_tag: layout_tag.clone(),
                    semantics_digest: state_semantics_digest(domain, &sem_slices),
                    elem_bytes,
                    align_bytes,
                    min_bytes,
                    alias_group: Some(2),
                    exact_state: true,
                });
                push_port(ExternalPortAbi {
                    slot: 0,
                    name: name.to_owned(),
                    access: PortAccess::ReadWrite,
                    repr_tag: repr_tag.clone(),
                    layout_tag: layout_tag.clone(),
                    elem_bytes,
                    align_bytes,
                    min_bytes,
                    alias_group: Some(2),
                    state_role: Some(role),
                });
            }
        }

        BindingCompatibilityKey::new(1, ports, states, canonical_precision_tag(&row_plan.precision))
    }

    fn select_row_plan(
        &self,
        key: &CompiledPlanKey,
        sources: &HashMap<String, &'static str>,
        exchanges: Option<&Arc<RankExchanges>>,
        cache: &mut FormedRegionCompileCache,
        reuse: Option<Arc<TargetStepInputs>>,
    ) -> Result<SelectedTargetStep, StepBuildError> {
        #[cfg(test)]
        self.decode_plan_searches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _host_phase = seismic::host_trace::device_phase(seismic::host_trace::Phase::Compile, || self.device.device_id().to_string());
        let source = TargetStepSource {
            device: &self.device,
            charges: &self.charges,
            device_id: self.device_id,
            geometry: &self.geometry,
            plan: &self.plan,
            state_plan: self.state_plan.as_ref(),
            weights: bind::RegionWeights::Bound(&self.weights, &self.ngram_tables,self.per_layer.as_ref()),
            graph_captured: self.captures_target(key.row_class()),
            source_overrides: Some(sources),
            rank_exchanges: exchanges.map(Arc::as_ref),
            search: ComposedSearchContext::default(),
        };
        let projection = match reuse {
            Some(projection) => {
                seismic::host_trace::event("row_projection", "hit", || "same physical bindings".into());
                projection
            }
            None => {
                seismic::host_trace::event("row_projection", "miss", || "build and resolve entry bindings".into());
                Arc::new(source.project(key, source.inputs(key, None)?)?)
            }
        };
        let (fused_plan, elided_scratch) = source.select(key, cache, &projection)?;
        Ok(SelectedTargetStep { projection, fused_plan, elided_scratch })
    }

    fn form_row_plan(
        &self,
        key: &CompiledPlanKey,
        sources: &HashMap<String, &'static str>,
        exchanges: Option<&Arc<RankExchanges>>,
        cache: &mut FormedRegionCompileCache,
    ) -> Result<CompiledRowPlan, StepBuildError> {
        let selected = self.select_row_plan(key, sources, exchanges, cache, None)?;
        let compiled = self.compile_row_plan(selected)?;
        let scratch = self.allocate_row_scratch(key.step_key.row_class, &compiled.elided_scratch)?;
        Ok(self.assemble_row_plan(key, exchanges, compiled, scratch))
    }

    fn try_recycle_scratch(
        &self,
        key: &CompiledPlanKey,
        replacing: Option<&FamilyId>,
        elided_scratch: &bind::ElidedScratchSet,
    ) -> Result<Option<(StepScratchBuffers, RecycledScratchRollback)>, StepBuildError> {
        // Exact traversal and dispatch extents can change within a bucket.
        // Only the backing layout survives. Never move the old template or
        // graph, and never borrow from an admitted trial or a pinned launch.
        let Some(family) = replacing else {
            return Ok(None);
        };
        let recycled = self.generation_registry.with_idle_payload(family, |old| {
            if old.elided_scratch != *elided_scratch {
                return None;
            }
            let mut runtime = old.runtime.lock().expect("row workspace lock");
            runtime
                .slots
                .iter_mut()
                .enumerate()
                .find_map(|(slot_idx, slot)| {
                    let prior = slot.as_ref()?;
                    if prior.last_in_flight.as_ref().is_some_and(|fence| {
                        !fence.is_retired() || fence.wait_retired().is_err()
                    }) {
                        return None;
                    }
                    let prior_rows = prior.scratch.rows;
                    let taken = slot.take().expect("checked Some above");
                    Some((slot_idx, prior_rows, taken))
                })
        });
        let Some((
            slot_idx,
            prior_rows,
            ScratchSlotRuntime {
                mut scratch,
                template,
                last_in_flight,
            },
        )) = recycled
        else {
            return Ok(None);
        };
        // Binding compatibility uses the capacity view even after a short
        // direct dispatch. Upload slices it again for this call.
        // `set_active_rows` is transactional: on any failure (bounds, mid-slice,
        // or certification), every view, host shadow, and `scratch.rows == prior_rows`
        // is unchanged, so `template` remains valid over the exact original views.
        if let Err(err) = scratch.set_active_rows(key.row_class().rows()) {
            assert_eq!(
                scratch.rows, prior_rows,
                "invariant violated: transactional set_active_rows failure altered rows ({} != {prior_rows})",
                scratch.rows
            );
            self.restore_slot_runtime(
                family,
                slot_idx,
                ScratchSlotRuntime {
                    scratch,
                    template,
                    last_in_flight,
                },
            );
            return Err(StepGraphError::DispatchFailed(err).into());
        }
        Ok(Some((
            scratch,
            RecycledScratchRollback {
                source_family: family.clone(),
                slot_idx,
                prior_rows,
                template,
                last_in_flight,
            },
        )))
    }

    fn restore_slot_runtime(
        &self,
        source_family: &FamilyId,
        slot_idx: usize,
        restored: ScratchSlotRuntime,
    ) {
        let put_back = self.generation_registry.with_idle_payload(source_family, |old| {
            let mut runtime = old.runtime.lock().expect("row workspace lock");
            assert!(
                runtime.slots[slot_idx].is_none(),
                "invariant violated: recycled scratch slot {slot_idx} of {} was reoccupied before rollback",
                source_family.0
            );
            runtime.slots[slot_idx] = Some(restored);
            Some(())
        });
        assert!(
            put_back.is_some(),
            "invariant violated: failed to restore recycled scratch slot {slot_idx} to {}",
            source_family.0
        );
    }

    fn restore_recycled_scratch(
        &self,
        row_plan: Arc<CompiledRowPlan>,
        rollback: RecycledScratchRollback,
    ) {
        let plan = Arc::try_unwrap(row_plan).unwrap_or_else(|_| {
            panic!(
                "invariant violated: failed registration for {} retained external Arc to unpublished row_plan",
                rollback.source_family.0
            )
        });
        let mut runtime = plan.runtime.into_inner().expect("row workspace lock");
        let ScratchSlotRuntime { mut scratch, .. } = runtime.slots[0].take().unwrap_or_else(|| {
            panic!(
                "invariant violated: unpublished row_plan missing slot 0 during rollback for {}",
                rollback.source_family.0
            )
        });
        // `set_active_rows` is transactional: if restoring `prior_rows` fails,
        // `scratch` remains consistent at its committed row count and we MUST
        // drop `rollback.template` rather than pairing an old template with
        // differently-sized views.
        let template = if scratch.set_active_rows(rollback.prior_rows).is_ok() {
            rollback.template
        } else {
            None
        };
        self.restore_slot_runtime(
            &rollback.source_family,
            rollback.slot_idx,
            ScratchSlotRuntime {
                scratch,
                template,
                last_in_flight: rollback.last_in_flight,
            },
        );
    }

    fn allocate_row_scratch(
        &self,
        row_class: RowClass,
        elided_scratch: &bind::ElidedScratchSet,
    ) -> Result<StepScratchBuffers, StepBuildError> {
        StepScratchBuffers::allocate_with_elided(
            &self.charges,
            &self.geometry,
            &self.plan,
            row_class,
            elided_scratch,
            self.weights.embedding_table.is_streamed(),
        )
        .map_err(StepBuildError::Storage)
    }

    fn compile_row_plan(
        &self,
        selected: SelectedTargetStep,
    ) -> Result<CompiledTargetStep, StepBuildError> {
        let _host_phase = seismic::host_trace::device_phase(seismic::host_trace::Phase::Compile, || self.device.device_id().to_string());
        let SelectedTargetStep { projection, fused_plan, elided_scratch } = selected;
        let plan = seismic::step::compile(fused_plan.graph().clone(), &self.charges)?;
        let code_digest = plan.graph().producer_digest();
        let producers = trial::state_producers(&projection.layout, &projection.graph);
        let state_producers = trial::producer_digests(producers, &fused_plan);
        Ok(CompiledTargetStep {
            projection,
            fused_plan,
            elided_scratch,
            plan,
            code_digest,
            state_producers,
        })
    }

    fn assemble_row_plan(
        &self,
        key: &CompiledPlanKey,
        exchanges: Option<&Arc<RankExchanges>>,
        compiled: CompiledTargetStep,
        scratch: StepScratchBuffers,
    ) -> CompiledRowPlan {
        let CompiledTargetStep {
            projection,
            fused_plan,
            elided_scratch,
            plan,
            code_digest,
            state_producers,
        } = compiled;
        CompiledRowPlan {
            #[cfg(feature = "machine-line")]
            trace_family: {
                format!("{}:precision={}", self.binding_label(key), canonical_precision_tag(&key.precision)).into()
            },
            rank_exchanges: exchanges.cloned(),
            precision: key.precision.clone(),
            state_producers,
            projection,
            fused_plan,
            code_digest,
            elided_scratch,
            output_pool: StepOutputPool::default(),
            runtime: Mutex::new(CompiledRowPlanRuntime {
                plan,
                slots: [
                    Some(ScratchSlotRuntime {
                        scratch,
                        template: None,
                        last_in_flight: None,
                    }),
                    None,
                ],
                last_slot: 0,
                template_builds: 0,
                last_reported_mode: None,
            }),
        }
    }

    fn lookup_history_reuse_window(
        &mut self,
        key: &CompiledPlanKey,
        exchanges: Option<&Arc<RankExchanges>>,
    ) -> Option<FamilyId> {
        if !self.source_overrides.is_empty()
            || self.device.is_qualification()
            || self.device.is_step_experiment()
            || !key.row_class().is_decode()
            || self.history_windows.is_empty()
        {
            return None;
        }
        // Prune any window whose anchor family is no longer live in
        // `registered_families` (e.g. after `trial.rs` replaces registrations).
        self.history_windows.retain(|family, window| {
            self.registered_families.get(&window.anchor_key) == Some(family)
        });
        let matched_family = self
            .history_windows
            .values()
            .find(|window| window.matches(key))
            .map(|window| window.family.clone())?;
        let active = self.generation_registry.pin_current(&matched_family).ok()?;
        if active.payload().projection.graph.is_graph_captured()
            != self.captures_target(key.row_class())
        {
            return None;
        }
        if let Some(shared) = exchanges {
            let matched_comm = active
                .payload()
                .rank_exchanges
                .as_ref()
                .is_some_and(|old| Arc::ptr_eq(old, shared) || old == shared);
            if !matched_comm {
                // Collective communicator changed — never reuse across communicators.
                drop(active);
                self.evict_rows(|rows| rows == key.row_class().rows());
                return None;
            }
        } else if active.payload().rank_exchanges.is_some() {
            return None;
        }
        Some(matched_family)
    }

    fn certify_decode_history_window(
        &mut self,
        key: &CompiledPlanKey,
        family: &FamilyId,
        exchanges: Option<&Arc<RankExchanges>>,
        prior_span: u32,
    ) {
        if !self.source_overrides.is_empty()
            || self.device.is_qualification()
            || self.device.is_step_experiment()
            || !key.row_class().is_decode()
        {
            return;
        }
        let Some(workload) = key.workload.as_ref() else {
            return;
        };
        if workload.dispatch_rows != 1 {
            return;
        }
        let HistoryInput::Observed(ref obs) = workload.history else {
            return;
        };
        if obs.is_empty() {
            return;
        }
        let mut base_bounds = BTreeMap::new();
        for (&block, history) in obs {
            let Some(bound) = BlockHistoryWindow::from_observed(history) else {
                return;
            };
            base_bounds.insert(block, bound);
        }
        let Ok(active) = self.generation_registry.pin_current(family) else {
            return;
        };
        let split_by_node = active.payload().fused_plan.decode_split_counts_by_node();
        let mut id_to_split = HashMap::new();
        for (pos, node) in active.payload().projection.graph.nodes().iter().enumerate() {
            if let Some(&split) = split_by_node.get(&pos) {
                id_to_split.insert(node.id, split);
            }
        }
        let mut split_by_block = BTreeMap::new();
        for block in &active.payload().projection.layout.blocks {
            if let Some(id) = block.mixer.history_node() {
                if let Some(&split) = id_to_split.get(&id) {
                    split_by_block.insert(block.block_index, split);
                }
            }
        }
        let desired_span = if prior_span == 0 {
            INITIAL_HISTORY_WINDOW_SPAN
        } else {
            prior_span
                .saturating_mul(4)
                .clamp(INITIAL_HISTORY_WINDOW_SPAN, MAX_HISTORY_WINDOW_SPAN)
        };
        let mut max_delta = BTreeMap::new();
        let mut min_active_t = u32::MAX;
        for (&block, bound) in &base_bounds {
            if bound.lo == 0 {
                max_delta.insert(block, 0u32);
                continue;
            }
            let cap = block_history_cap(&self.geometry, block);
            let cap_room = cap.saturating_sub(bound.lo);
            // When `split_count > isqrt(T)`, `decode_split_counts` only keeps
            // `split_count` as a quotient representative through `s * ceil(T / s)`.
            // Clamp the window at that exact quotient boundary so a genuine
            // split-count transition is never skipped.
            let quotient_room = match split_by_block.get(&block).copied() {
                Some(split) if split > 1 && u64::from(split) > u64::from(bound.lo).isqrt() => {
                    let t = u64::from(bound.lo);
                    let s = u64::from(split);
                    let chunk = t.div_ceil(s);
                    let upper = s.saturating_mul(chunk);
                    u32::try_from(upper.saturating_sub(t)).unwrap_or(u32::MAX)
                }
                _ => u32::MAX,
            };
            let room = desired_span.min(cap_room).min(quotient_room);
            if room > 0 {
                min_active_t = min_active_t.min(bound.lo);
            }
            max_delta.insert(block, room);
        }
        let overall_max = max_delta.values().copied().max().unwrap_or(0);
        if overall_max == 0 {
            return;
        }
        let mut probe_delta = overall_max.min(min_active_t.max(16));
        let mut cache = std::mem::take(&mut self.region_cache);
        let projection = Arc::clone(&active.payload().projection);
        for attempt in 0..=MAX_HISTORY_WINDOW_HALVINGS {
            if probe_delta == 0 || (attempt > 0 && probe_delta < MIN_HISTORY_WINDOW_PROBE) {
                break;
            }
            let mut shifted = BTreeMap::new();
            let mut valid_shift = true;
            for (&block, history) in obs {
                let delta = probe_delta.min(max_delta[&block]);
                match shift_observed_history(history, delta) {
                    Some(next) => {
                        shifted.insert(block, next);
                    }
                    None => {
                        valid_shift = false;
                        break;
                    }
                }
            }
            if !valid_shift {
                break;
            }
            let mut probe_key = key.clone();
            if let Some(ref mut probe_w) = probe_key.workload {
                probe_w.history = HistoryInput::Observed(shifted);
            }
            let probe_res = self.select_row_plan(
                &probe_key,
                &self.source_overrides,
                exchanges,
                &mut cache,
                Some(Arc::clone(&projection)),
            );
            let matched = match probe_res {
                Ok(probe_selected) => {
                    let same = probe_selected.matches_generation(active.payload(), exchanges);
                    drop(probe_selected);
                    same
                }
                Err(_) => false,
            };
            cache.retain_pinned();
            if matched {
                let mut certified_bounds = BTreeMap::new();
                for (&block, bound) in &base_bounds {
                    let delta = probe_delta.min(max_delta[&block]);
                    certified_bounds.insert(
                        block,
                        BlockHistoryWindow {
                            kind: bound.kind,
                            lo: bound.lo,
                            hi: bound.lo.saturating_add(delta),
                        },
                    );
                }
                let mut domain_bounds = Vec::with_capacity(certified_bounds.len());
                let mut fast_match_eligible = matches!(workload.scan_visits, ScanVisitsInput::Observed(_));
                if let Some(state_shapes) = workload.state.as_ref() {
                    for (&block, &bound) in &certified_bounds {
                        match state_shapes.domain(block) {
                            Some(domain) => {
                                if !domain_bounds.contains(&(domain, bound)) {
                                    domain_bounds.push((domain, bound));
                                }
                            }
                            None => {
                                fast_match_eligible = false;
                            }
                        }
                    }
                } else {
                    fast_match_eligible = false;
                }
                let has_recurrent_scan_block = self.plan.blocks().iter().any(|op| {
                    matches!(
                        op.mixer(),
                        crate::MixerProgramSlot::Recurrent(_)
                            | crate::MixerProgramSlot::StateSpace(_)
                    )
                });
                let has_short_conv_block = self
                    .plan
                    .blocks()
                    .iter()
                    .any(|op| matches!(op.mixer(), crate::MixerProgramSlot::ShortConv(_)));
                let (expected_recurrent_visits, expected_short_conv_visits) =
                    if let ScanVisitsInput::Observed(ref scan_map) = workload.scan_visits {
                        let rec = self.plan.blocks().iter().enumerate().find_map(|(b, op)| {
                            matches!(
                                op.mixer(),
                                crate::MixerProgramSlot::Recurrent(_)
                                    | crate::MixerProgramSlot::StateSpace(_)
                            )
                            .then(|| scan_map.get(&b).cloned())
                            .flatten()
                        });
                        let sc = self.plan.blocks().iter().enumerate().find_map(|(b, op)| {
                            matches!(op.mixer(), crate::MixerProgramSlot::ShortConv(_))
                                .then(|| scan_map.get(&b).cloned())
                                .flatten()
                        });
                        for (b, op) in self.plan.blocks().iter().enumerate() {
                            match op.mixer() {
                                crate::MixerProgramSlot::Recurrent(_)
                                | crate::MixerProgramSlot::StateSpace(_) => {
                                    if scan_map.get(&b) != rec.as_ref() {
                                        fast_match_eligible = false;
                                    }
                                }
                                crate::MixerProgramSlot::ShortConv(_) => {
                                    if scan_map.get(&b) != sc.as_ref() {
                                        fast_match_eligible = false;
                                    }
                                }
                                _ => {}
                            }
                        }
                        (rec, sc)
                    } else {
                        (None, None)
                    };
                seismic::host_trace::event("row_plan", "certify_window", || {
                    format!("{} certified forward span +{probe_delta}", family.0)
                });
                self.history_windows.insert(
                    family.clone(),
                    HistoryReuseWindow {
                        anchor_key: key.clone(),
                        family: family.clone(),
                        certified_generation: active.generation_id(),
                        bounds: certified_bounds,
                        domain_bounds,
                        has_recurrent_scan_block,
                        expected_recurrent_visits,
                        has_short_conv_block,
                        expected_short_conv_visits,
                        fast_match_eligible,
                        certified_span: probe_delta,
                    },
                );
                break;
            }
            probe_delta /= 2;
        }
        self.region_cache = cache;
    }

    fn ensure_compiled_plan(
        &mut self,
        key: &CompiledPlanKey,
        exchanges: Option<&Arc<RankExchanges>>,
    ) -> Result<FamilyId, StepBuildError> {
        if let Some(family) = self.registered_families.get(key).cloned() {
            if let Some(shared) = exchanges {
                let active = self.generation_registry.pin_current(&family)
                    .expect("registered rank generation");
                if active.payload().rank_exchanges.as_ref().is_some_and(|old|
                    Arc::ptr_eq(old, shared) || old == shared
                ) {
                    seismic::host_trace::event("row_plan", "hit", || format!("{} collective opening matched", family.0));
                    drop(active);
                    self.record_row_class_lru(key.step_key.row_class);
                    return Ok(family);
                }
                // The collective opening changed. Never issue an old variant
                // on a different communicator, even at identical row shape.
                seismic::host_trace::event("row_plan", "miss", || format!("{} collective opening changed", family.0));
                drop(active);
                self.evict_rows(|rows| rows == key.row_class().rows());
            } else {
                seismic::host_trace::event("row_plan", "hit", || family.0.clone());
                self.record_row_class_lru(key.step_key.row_class);
                return Ok(family);
            }
        } else if let Some(family) = self.lookup_history_reuse_window(key, exchanges) {
            seismic::host_trace::event("row_plan", "window_hit", || family.0.clone());
            self.record_row_class_lru(key.step_key.row_class);
            return Ok(family);
        } else {
            seismic::host_trace::event("row_plan", "miss", || {
                let previous = self.registered_families.keys().find(|old| old.same_variant(key));
                let reason = match previous {
                    None if self.registered_families.is_empty() => "no registered family".to_owned(),
                    None => {
                        let differences: std::collections::BTreeSet<_> = self.registered_families.keys().map(|old| {
                            let mut changed = Vec::new();
                            if old.row_class() != key.row_class() { changed.push("row class"); }
                            if old.step_key.demand_bits != key.step_key.demand_bits { changed.push("demand"); }
                            if old.selection_mode != key.selection_mode { changed.push("selection"); }
                            if old.has_mask != key.has_mask { changed.push("mask"); }
                            if old.overlays != key.overlays { changed.push("overlays"); }
                            if old.router_probes != key.router_probes { changed.push("router probes"); }
                            if old.precision != key.precision { changed.push("precision"); }
                            changed.join(",")
                        }).collect();
                        format!("registered variants differ in {differences:?}")
                    }
                    Some(old) => match (&old.workload, &key.workload) {
                        (Some(a),Some(b)) => {
                            let mut changed = Vec::new();
                            macro_rules! diff {
                                ($($field:ident),*) => { $(if a.$field != b.$field { changed.push(stringify!($field)); })* }
                            }
                            diff!(experts,state,dispatch_rows,out_rows,feature_rows,select_rows,mask_count,has_mask,
                                overlay_rows,recurrent_slots,visible_segments,history,scan_visits);
                            format!("workload changed: {}", changed.join(","))
                        }
                        _ => "workload specialization presence changed".to_owned(),
                    }
                };
                format!("{reason} for {:?} demand {:x} selection {} masks {} overlays {} probes {} precision {:?}",
                    key.row_class(), key.step_key.demand_bits, key.selection_mode.as_str(),
                    key.has_mask, key.overlays, key.router_probes.len(), key.precision)
            });
        }
        if !self.source_overrides.is_empty() {
            return Err(StepGraphError::DispatchFailed(
                "the replacement source has no admitted trial for this step variant".into(),
            ).into());
        }
        let mut cache = std::mem::take(&mut self.region_cache);
        let previous = key.workload.as_ref().and_then(|work| {
            self.registered_families.iter()
                .filter(|(old, _)| old.workload.is_some() && old.same_variant(key))
                .max_by_key(|(old, _)| old.workload.as_ref().is_some_and(|prior| prior.same_binding(work)))
        });
        let replacing = previous.map(|(_, id)| id.clone());
        let prior_span = replacing
            .as_ref()
            .and_then(|id| self.history_windows.get(id))
            .filter(|w| w.is_forward_continuation(key))
            .map_or(0, |w| w.certified_span);
        let reuse = previous.and_then(|(old, id)| {
            if !old.workload.as_ref()?.same_binding(key.workload.as_ref()?) {
                return None;
            }
            let active = self.generation_registry.pin_current(id).expect("registered generation");
            let projection = &active.payload().projection;
            (projection.graph.is_graph_captured() == self.captures_target(key.row_class()))
                .then(|| Arc::clone(projection))
        });
        let plan = self.select_row_plan(key, &self.source_overrides, exchanges, &mut cache, reuse);
        if key.workload.is_some() {
            cache.retain_pinned();
        }
        self.region_cache = cache;
        let selected = plan?;
        let family = self.family_id_for_key(key);
        // A fresh authorized selection is mandatory for a changed valuation.
        // Reuse only its execution. No quote is read from the active plan.
        if let Some(previous) = replacing.as_ref() {
            let active = self.generation_registry.pin_current(previous).expect("registered generation");
            if selected.matches_generation(active.payload(), exchanges) {
                self.generation_registry.reassociate(previous, &active, family.clone())
                    .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
                seismic::host_trace::event("row_generation", "reuse", || format!(
                    "generation {} reselected from {} for {}", active.generation_id(), previous.0, family.0
                ));
                self.record_family(key, family.clone(), Some(previous.clone()));
                self.certify_decode_history_window(key, &family, exchanges, prior_span);
                return Ok(family);
            }
            seismic::host_trace::event("row_generation", "change", || "reselected execution changed".into());
        }
        // Compile the step plan BEFORE evicting row classes or borrowing any
        // recycled scratch slot, so compile failures leave prior generations
        // untouched.
        let compiled = self.compile_row_plan(selected)?;
        // Evict stale segment geometries or the oldest non-decode class BEFORE
        // allocating scratch for this new row class, after compilation succeeds.
        self.prepare_row_class_slot(key.step_key.row_class);
        let (scratch, recycled_rollback) = match self.try_recycle_scratch(
            key,
            replacing.as_ref(),
            &compiled.elided_scratch,
        )? {
            Some((scratch, rollback)) => (scratch, Some(rollback)),
            None => match self.allocate_row_scratch(key.step_key.row_class, &compiled.elided_scratch) {
                Ok(scratch) => (scratch, None),
                Err(err) => {
                    let target_rows = key.step_key.row_class.rows();
                    if self.evict_rows(|rows| rows > bind::VERIFY_MAX_ROWS && rows != target_rows) > 0 {
                        (
                            self.allocate_row_scratch(
                                key.step_key.row_class,
                                &compiled.elided_scratch,
                            )?,
                            None,
                        )
                    } else {
                        return Err(err);
                    }
                }
            },
        };
        let row_plan = Arc::new(self.assemble_row_plan(key, exchanges, compiled, scratch));
        let compat_key = self.binding_compatibility_key_for_plan(key, &row_plan);
        let graph_digest = GraphCompatDigest(row_plan.code_digest);
        let generation = match self.generation_registry.register_family(
            family.clone(),
            compat_key,
            graph_digest,
            Arc::clone(&row_plan),
            None,
        ) {
            Ok(generation) => generation,
            Err(err) => {
                if let Some(rollback) = recycled_rollback {
                    self.restore_recycled_scratch(row_plan, rollback);
                }
                return Err(StepBuildError::StepGraph(StepGraphError::DispatchFailed(
                    err.to_string(),
                )));
            }
        };
        seismic::host_trace::event("row_generation", "register", || format!(
            "{} generation {generation} replaces {:?}", family.0, replacing.as_ref().map(|old| old.0.as_str())
        ));
        self.record_family(key, family.clone(), None);
        self.certify_decode_history_window(key, &family, exchanges, 0);
        Ok(family)
    }

    /// One served shape per variant. A trial can have admitted several
    /// siblings. Retire all superseded registrations, including siblings
    /// of a moved generation. Existing submissions own their pins.
    fn record_family(&mut self, key: &CompiledPlanKey, family: FamilyId, moved: Option<FamilyId>) {
        if key.workload.is_some() {
            self.registered_families.retain(|old, id| {
                if old.workload.is_none() || !old.same_variant(key) {
                    return true;
                }
                if moved.as_ref() != Some(&*id) {
                    assert!(self.generation_registry.remove_family(id));
                }
                self.history_windows.remove(id);
                false
            });
            self.region_cache.retain_pinned();
        }
        self.registered_families.insert(key.clone(), family);
        self.record_row_class_lru(key.step_key.row_class);
    }
}

fn canonical_precision_tag(precision: &PrecisionContract) -> String {
    serde_json::to_string(precision).expect("PrecisionContract serializes deterministically")
}

fn element_storage_bytes(elem: seismic::Element) -> u32 {
    if let Some(dt) = elem.dtype() {
        return dt.bytes() as u32;
    }
    if let Some(group) = elem.logical_group() {
        if let Ok((bytes, _)) = seismic::Tensor::canonical_layout(elem, &[1, group]) {
            if let Ok(b) = u32::try_from(bytes) {
                if b > 0 {
                    return b;
                }
            }
        }
    }
    1
}

fn canonical_shape_tag(extents: &[u64]) -> String {
    let mut out = String::from("shape[");
    for (i, d) in extents.iter().enumerate() {
        if i > 0 {
            out.push('x');
        }
        out.push_str(&d.to_string());
    }
    out.push(']');
    out
}

fn port_from_tensor(
    slot: usize,
    name: impl Into<String>,
    access: PortAccess,
    tensor: &seismic::Tensor,
    extra_layout: Option<&str>,
    alias_group: Option<u32>,
    state_role: Option<StateRole>,
) -> ExternalPortAbi {
    let elem = tensor.element();
    let extents = tensor.extents();
    let elem_bytes = element_storage_bytes(elem);
    let (canonical_bytes, align_bytes) =
        seismic::Tensor::canonical_layout(elem, extents).unwrap_or_else(|_| {
            (
                tensor.byte_len(),
                u64::from(elem_bytes).next_power_of_two(),
            )
        });
    let mut layout_tag = format!("{}:{}", elem.layout().as_str(), canonical_shape_tag(extents));
    if let Some(extra) = extra_layout {
        layout_tag.push(':');
        layout_tag.push_str(extra);
    }
    ExternalPortAbi {
        slot,
        name: name.into(),
        access,
        repr_tag: elem.name().to_owned(),
        layout_tag,
        elem_bytes,
        align_bytes,
        min_bytes: tensor.byte_len().max(canonical_bytes),
        alias_group,
        state_role,
    }
}

#[allow(clippy::too_many_arguments)]
fn port_from_canonical_shape(
    slot: usize,
    name: impl Into<String>,
    access: PortAccess,
    elem: seismic::Element,
    extents: &[u64],
    extra_layout: Option<&str>,
    alias_group: Option<u32>,
    state_role: Option<StateRole>,
) -> ExternalPortAbi {
    let elem_bytes = element_storage_bytes(elem);
    let (min_bytes, align_bytes) =
        seismic::Tensor::canonical_layout(elem, extents).unwrap_or_else(|_| {
            let count = extents
                .iter()
                .copied()
                .fold(1u64, |acc, d| acc.saturating_mul(d));
            (
                count.saturating_mul(u64::from(elem_bytes)),
                u64::from(elem_bytes).next_power_of_two(),
            )
        });
    let mut layout_tag = format!("{}:{}", elem.layout().as_str(), canonical_shape_tag(extents));
    if let Some(extra) = extra_layout {
        layout_tag.push(':');
        layout_tag.push_str(extra);
    }
    ExternalPortAbi {
        slot,
        name: name.into(),
        access,
        repr_tag: elem.name().to_owned(),
        layout_tag,
        elem_bytes,
        align_bytes,
        min_bytes,
        alias_group,
        state_role,
    }
}

fn canonical_dtype_name(dtype: seismic::DType) -> &'static str {
    match dtype {
        seismic::DType::F16 => "f16",
        seismic::DType::BF16 => "bf16",
        seismic::DType::F32 => "f32",
        seismic::DType::I32 => "i32",
        seismic::DType::U32 => "u32",
        seismic::DType::U64 => "u64",
        seismic::DType::Bool => "bool",
    }
}

fn element_for_dtype(dtype: seismic::DType) -> seismic::Element {
    seismic::Element::named(canonical_dtype_name(dtype)).unwrap_or_else(seismic::Element::u32)
}

fn canonical_codec_tag(codec: magnitude_state::Codec) -> String {
    match codec {
        magnitude_state::Codec::Dense { dtype } => {
            format!("dense:{}", canonical_dtype_name(dtype))
        }
        magnitude_state::Codec::Affine {
            bits,
            group,
            scale_dtype,
        } => {
            format!(
                "affine:b{bits}:g{group}:s{}",
                canonical_dtype_name(scale_dtype)
            )
        }
        magnitude_state::Codec::RotatedLloydMax {
            bits,
            norm_dtype,
            sign_seed,
        } => {
            format!(
                "rotated_lloyd_max:b{bits}:n{}:seed{sign_seed}",
                canonical_dtype_name(norm_dtype)
            )
        }
    }
}

fn codec_primary_element(codec: magnitude_state::Codec) -> seismic::Element {
    match codec {
        magnitude_state::Codec::Dense { dtype } => element_for_dtype(dtype),
        magnitude_state::Codec::Affine { .. } | magnitude_state::Codec::RotatedLloydMax { .. } => {
            seismic::Element::u32()
        }
    }
}

fn derive_kv_slab_contract(
    state_plan: Option<&StateResourcePlan>,
    fallback_regions: &[seismic::SlabRegion],
) -> (u64, u64, String) {
    if let Some(sp) = state_plan {
        let store = sp.target_state();
        let mut total_slab_bytes = 0u64;
        let mut max_align = 1u64;
        let mut slab_desc = Vec::with_capacity(store.domains.len());
        for (i, dom) in store.domains.iter().enumerate() {
            if let Ok(layout) = dom.slab_layout() {
                total_slab_bytes = total_slab_bytes.saturating_add(layout.slab_bytes);
                max_align = max_align.max(layout.slab_alignment);
                slab_desc.push(format!(
                    "d{i}:sr{}:pr{}:rb{}",
                    dom.slab_rows, dom.page_rows, dom.row_bytes
                ));
            }
        }
        if total_slab_bytes > 0 {
            return (
                total_slab_bytes,
                max_align,
                format!("paged_kv_slab:{}", slab_desc.join(",")),
            );
        }
    }
    let layout = seismic::SlabLayout::for_regions(1, 1, fallback_regions)
        .expect("valid KV SlabRegion layout");
    (
        layout.slab_bytes.max(1),
        layout.slab_alignment.max(1),
        format!("paged_kv_slab:regions_{}", fallback_regions.len()),
    )
}

/// Resident bank components in allocation order. A plan owns the actual
/// speculative tape length. Standalone targets use the non-drafting layout.
fn recurrent_bank_contract(
    decoder: &Decoder,
    plan: Option<&StateResourcePlan>,
) -> (Vec<seismic::SlabRegion>, Vec<Vec<u8>>) {
    let unplanned;
    let components = match plan {
        Some(plan) => &plan.target_state().recurrent_components,
        None => {
            unplanned = magnitude_state::ModelStateLayout::derive(
                decoder, &[], magnitude_state::KvCodec::Dense, 0,
            ).expect("validated recurrent state layout");
            &unplanned.target_recurrent
        }
    };
    let regions = magnitude_state::bank_regions(components);
    let mut semantics = Vec::with_capacity(regions.len() + 1);
    if matches!(decoder.residual, magnitude_family_contracts::ResidualForm::BlockAttention { .. }) {
        // Repeated visits can share weights but own four distinct windows.
        semantics.push(serde_json::to_vec(&(
            decoder.activation_dtype, &decoder.residual, &decoder.blocks,
        )).expect("serializable block-attention contract"));
    }
    for region in &regions {
        semantics.push(region.row_shape.iter().flat_map(|n| n.to_le_bytes()).collect());
    }
    (regions, semantics)
}

fn derive_bank_slab_contract(
    state_plan: Option<&StateResourcePlan>,
    fallback_regions: &[seismic::SlabRegion],
) -> (u64, u64, String) {
    if let Some(sp) = state_plan {
        let store = sp.target_state();
        let layout = store.bank_slab_layout().expect("validated recurrent slab layout")
            .expect("a recurrent state producer requires bank components");
        let banks = store.bank_slab_banks().expect("validated recurrent slab capacity");
        return (
            layout.slab_bytes.max(1),
            layout.slab_alignment.max(1),
            format!("recurrent_bank_slab:b{banks}:r{}", fallback_regions.len()),
        );
    }
    let layout = seismic::SlabLayout::for_regions(1, 1, fallback_regions)
        .expect("valid recurrent SlabRegion layout");
    (
        layout.slab_bytes.max(1),
        layout.slab_alignment.max(1),
        format!("recurrent_bank_slab:r{}", fallback_regions.len()),
    )
}

pub(crate) enum StepStateSource<'a> {
    Cached(&'a CachedState),
    Direct(&'a StateBindings),
}

/// Submit one revalidated step plan asynchronously via Lane 1's
/// [`CompiledStepPlan::execute_revalidated_async`] without blocking the caller,
/// binding the live [`GenerationPin`] into a mandatory [`PinnedStepCompletion`].
#[allow(clippy::too_many_arguments)]
fn execute_step_plan(
    device_backend: seismic::BackendName,
    charges: &seismic::Charges,
    ledgers: Option<&crate::memory::ledger::ScopedGroup>,
    decoder: &Decoder,
    target_plan: &TargetProgramPlan,
    pin: GenerationPin<CompiledRowPlan>,
    input: &StepUploadView<'_>,
    selection: AdmittedSelectionPlan,
    state_source: StepStateSource<'_>,
    rotary: &[Option<RotaryBuffers>],
    ngram_tables: &[Option<NGramBuffers>],
    weights: &TargetWeights,
    streamed_embedding: &mut Option<Arc<SharedOutcome>>,
    expert_bank: Option<&Arc<crate::experts::ExpertBank>>,
    per_layer: Option<&crate::resident_weights::ResidentPerLayer>,
    masks: &[Arc<[u32]>],
    waiter: &CompletionWaiter,
    step_generation: u64,
    source: StepSource<'_>,
    cancel: Option<&StepCancellationToken>,
    dispatcher: Option<&mut dyn CollectiveEffectDispatcher>,
    wire: CollectivePrecisionPolicy,
) -> Result<StepExecutionOutcome, SubmitError> {
        let _host_phase = seismic::host_trace::phase(seismic::host_trace::Phase::Rebind);
    // A streamed gather can outlive its caller and its compiled family. Do
    // not let DeviceTable evict a row until the prior reader has drained.
    SharedOutcome::wait_for_reuse(streamed_embedding).map_err(SubmitError::Device)?;
    seismic::host_trace::event("row_generation", "execute", || format!(
        "step {step_generation} generation {} backend {device_backend:?}", pin.generation_id()));
    let compiled = pin.payload();
    let precision = &compiled.precision;
    let mut rt = compiled
        .runtime
        .lock()
        .expect("compiled row plan runtime lock");

    let demand = input.plan_key.demand();
    let has_readout = demand.computes_features()
        || demand.computes_logits()
        || demand.contains(Demand::SELECT);

    if let Some(bank) = expert_bank {
        if !bank.is_resident_whole() {
            let _ = bank.stream_rings().poll_reclaim();
        }
    }

    if cancel.is_some_and(|c| c.is_cancelled()) {
        return Err(SubmitError::Device(DeviceError::Execution(
            "step Cancelled before host metadata upload".to_owned(),
        )));
    }
    // Double-buffered A/B scratch slot selection for `--lookahead on` overlap:
    // - If slot 0 is idle (no in-flight step or already retired), reuse slot 0
    //   with zero wait and zero extra slot-1 allocation.
    // - If slot 0 is still in flight on the GPU, switch to slot 1 (allocating
    //   slot 1 lazily once on first overlap) so step N uploads, prepares, and
    //   submits without waiting on step N - 1!
    // - If both slots are in flight, pick the older slot `(last_slot + 1) & 1`
    //   and wait ONLY on that slot (step N - 2) while step N - 1 runs on GPU.
    let slot_is_idle = |slot: &Option<ScratchSlotRuntime>| -> bool {
        match slot {
            None => true,
            Some(s) => s
                .last_in_flight
                .as_ref()
                .is_none_or(|prev| prev.is_retired()),
        }
    };
    let slot_idx = if slot_is_idle(&rt.slots[0]) {
        0usize
    } else if slot_is_idle(&rt.slots[1]) {
        1usize
    } else {
        (rt.last_slot + 1) & 1
    };

    // Fail-closed if the sibling slot (step N - 1) has already retired with a
    // device error so a failed predecessor never allows dependent KV publication
    // across alternating slots.
    if let Some(other) = rt.slots[slot_idx ^ 1].as_mut() {
        if other
            .last_in_flight
            .as_ref()
            .is_some_and(|prev| prev.is_retired())
        {
            SharedOutcome::wait_for_reuse(&mut other.last_in_flight).map_err(SubmitError::Device)?;
        }
    }

    // Wait ONLY for the prior in-flight submission sharing this chosen slot
    // (step N - 2 in steady-state pipelined decode, which is already retired).
    if let Some(slot) = rt.slots[slot_idx].as_mut() {
        SharedOutcome::wait_for_reuse(&mut slot.last_in_flight).map_err(SubmitError::Device)?;
    }
    if cancel.is_some_and(|c| c.is_cancelled()) {
        return Err(SubmitError::Device(DeviceError::Execution(
            "step Cancelled while waiting for prior step retirement".to_owned(),
        )));
    }
    if rt.slots[slot_idx].is_none() {
        let scratch = StepScratchBuffers::allocate_with_elided(
            charges,
            decoder,
            target_plan,
            input.plan_key.row_class,
            &compiled.elided_scratch,
            weights.embedding_table.is_streamed(),
        )?;
        rt.slots[slot_idx] = Some(ScratchSlotRuntime {
            scratch,
            template: None,
            last_in_flight: None,
        });
    }
    let dispatch_mode = if device_backend == seismic::BackendName::Cuda
        && rt.plan.graph().is_graph_captured()
    {
        RowDispatchMode::CudaGraphCaptured
    } else {
        RowDispatchMode::Direct
    };
    let has_stored_tables = ngram_tables
        .iter()
        .any(|entry| entry.as_ref().is_some_and(|bufs| bufs.stored.is_some()));
    // Upload host step metadata (`tokens`, `embedding_tokens`, `coordinates`,
    // `out_rows`, `draws`, `shaping_*`) into this slot's disjoint scratch
    // buffers BEFORE `rebind_and_revalidate` acquires `ExecutionHazardPin`s so
    // revalidation observes the newly uploaded generations and never collides
    // with `HostWriteCacheGuard`.
    let (device_selected_tokens, dispatch_rows) = {
        let slot = rt.slots[slot_idx]
            .as_mut()
            .expect("selected scratch slot initialized above");
        let device_selected_tokens = slot
            .scratch
            .upload_step_view(
                charges,
                decoder,
                target_plan,
                weights,
                per_layer,
                masks,
                has_stored_tables,
                input,
                selection,
                dispatch_mode,
            )?;
        slot.scratch.bind_conditioning(&compiled.projection.layout.entry, source)?;
        slot.scratch.upload_media_mask(source)?;
        if let StepSource::Rank(inputs) = source {
            if let Some(config) = &inputs.router_probe {
                slot.scratch.bind_router_probes(target_plan, &compiled.projection.layout, config)?;
            }
        }
        let dispatch_rows = slot.scratch.rows;
        (device_selected_tokens, dispatch_rows)
    };

    let bindings = BindingGenerations::from_graph(
        rt.plan.graph(),
        rt.plan.index_cache(),
        step_generation,
    );
    let failed_producers: HashMap<StepNodeId, String> = HashMap::new();
    let mut run = rt
        .plan
        .rebind_and_revalidate(None, bindings, &failed_producers, cancel)
        .map_err(|e| {
            SubmitError::Device(DeviceError::Execution(format!(
                "step revalidation failed: {e:?}"
            )))
        })?;

    // Identify the pinned generation, even on a replay that did no
    // formation during this step. Only the runtime proves retirement.
    #[cfg(feature = "machine-line")]
    let execution_domains = {
        use std::fmt::Write;
        let experiment = charges.device().is_step_experiment();
        let trace = seismic::host_trace::active();
        let mut domains = trace.then(Vec::new);
        if experiment || trace {
            let mut invocation = experiment.then(||
                format!("{}:actual_rows={}", compiled.trace_family, input.actual_rows));
            for domain in 0..input.history_domains.len() {
                let (_, primary) = input.history_domains.geometry(
                    domain, dispatch_rows, input.row_class.segments(),
                ).map_err(SubmitError::execution)?;
                let observed = seismic::measure::pricing::ObservedHistory { primary, picked: None };
                let digest = observed.digest();
                if let Some(values) = domains.as_mut() { values.push(digest); }
                if let Some(name) = invocation.as_mut() {
                    write!(name, ":domain_{domain}_visits_{digest:02x?}").unwrap();
                    if dispatch_rows == 1 {
                        write!(name, "_tokens_{}", observed.primary.at(0, 1)
                            .expect("validated history ranges")).unwrap();
                    }
                }
            }
            if let Some(name) = invocation {
                run.identify_step_experiment(&name, pin.generation_id().0, compiled.code_digest);
            }
        }
        domains
    };

    let mut queued_stored_reads = {
        let slot = rt.slots[slot_idx]
            .as_ref()
            .expect("selected scratch slot initialized above");
        QueuedStoredReads::queue_and_wait(
            ngram_tables,
            source,
            slot.scratch.uploaded_tokens(),
            slot.scratch.uploaded_media_mask(),
        )?
    };

    // The table's host checks have settled every mesh slot. Only now can
    // a captured execution publish that it finished consuming the rows.
    if matches!(dispatch_mode, RowDispatchMode::CudaGraphCaptured) {
        for (_, step) in &queued_stored_reads.reads {
            seismic::step::decoder::capture_table_read(&mut run, &step.gate, &step.read, step.value);
        }
    }

    let rank_fault = match source {
        StepSource::Rank(inputs) => inputs.fault,
        _ => None,
    };
    if let Some((rank, RankFault::AfterStoredReads)) = rank_fault {
        return Err(SubmitError::Device(DeviceError::Execution(format!(
            "simulated failure after ngram StoredTable::queue on rank {rank}"
        ))));
    }
    let output_lease = if has_readout {
        let lease = Rc::new(
            compiled
                .output_pool
                .acquire(
                    charges,
                    decoder,
                    target_plan,
                    demand,
                    selection,
                    dispatch_rows,
                )?,
        );
        if let Some((rank, RankFault::AfterOutputLease)) = rank_fault {
            return Err(SubmitError::Device(DeviceError::Execution(format!(
                "simulated failure after output lease acquisition on rank {rank}"
            ))));
        }
        if selection.mode.samples() {
            if let bind::TokenInputView::Host(host_tokens) = input.tokens {
                if let Some(tr_buf) = lease.buffers().token_rows.as_ref() {
                    let slot = rt.slots[slot_idx]
                        .as_mut()
                        .expect("selected scratch slot initialized above");
                    slot.scratch
                        .upload_token_rows(tr_buf, host_tokens, dispatch_rows)?;
                }
            }
        }
        Some(lease)
    } else {
        None
    };

    // Ensure this scratch slot's bind-once step template matches the current
    // state backing identity. Each scratch slot owns its own template so slot 0
    // and slot 1 never cross-bind each other's scratch buffers.
    let mut rebuilt_template = false;
    {
        let slot = rt.slots[slot_idx]
            .as_mut()
            .expect("selected scratch slot initialized above");
        let trace_template = |needs_build: bool, previous_rows: Option<usize>| {
            seismic::host_trace::event("step_template", if needs_build { "miss" } else { "hit" }, || {
                let reason = match previous_rows {
                    None => "empty scratch slot",
                    Some(old) if old != dispatch_rows => "dispatch row count changed",
                    Some(_) if needs_build => "state backing identity changed",
                    Some(_) => "matching rows and state backing",
                };
                format!("slot {slot_idx} rows {previous_rows:?} -> {dispatch_rows}: {reason}")
            });
        };
        match state_source {
            StepStateSource::Cached(cached) => {
                let needs_build = match slot.template.as_mut() {
                    Some(tpl)
                        if tpl.dispatch_rows() == dispatch_rows
                            && tpl.cached_state_generation() == Some(cached.generation) =>
                    {
                        false
                    }
                    Some(tpl)
                        if tpl.dispatch_rows() == dispatch_rows
                            && tpl.matches_identity(&cached.identity) =>
                    {
                        tpl.set_cached_state_generation(Some(cached.generation));
                        false
                    }
                    _ => true,
                };
                trace_template(needs_build, slot.template.as_ref().map(|tpl| tpl.dispatch_rows()));
                if needs_build {
                    let tpl = BoundStepTemplate::build(
                        &compiled.projection.layout,
                        decoder,
                        target_plan,
                        precision,
                        selection.has_mask,
                        weights,
                        expert_bank,
                        per_layer,
                        &cached.bindings,
                        cached.identity.clone(),
                        Some(cached.generation),
                        &cached.kv_index,
                        rotary,
                        ngram_tables,
                        &cached.ngram_arenas,
                        &cached.indexer_planes,
                        &slot.scratch,
                        &compiled.fused_plan,
                    )
                    .map_err(|e| {
                        SubmitError::Device(DeviceError::Execution(format!(
                            "step template build failed: {e:?}"
                        )))
                    })?;
                    slot.template = Some(tpl);
                    rebuilt_template = true;
                }
            }
            StepStateSource::Direct(state) => {
                let needs_build = !slot.template.as_ref().is_some_and(|tpl| {
                    tpl.dispatch_rows() == dispatch_rows && tpl.matches_bindings(state)
                });
                trace_template(needs_build, slot.template.as_ref().map(|tpl| tpl.dispatch_rows()));
                if needs_build {
                    let state_identity = StateBackingIdentity::from_bindings(state);
                    let kv_index = KvPlaneIndex::from_planes(&state.kv_planes);
                    let ngram_arenas = state.ngram_arena_views(decoder).map_err(|e| {
                        SubmitError::Device(DeviceError::Execution(format!(
                            "step ngram arena views failed: {e}"
                        )))
                    })?;
                    let indexer_planes = state.selection_views(decoder, &kv_index).map_err(|e| {
                        SubmitError::Device(DeviceError::Execution(format!(
                            "step indexer plane views failed: {e}"
                        )))
                    })?;
                    let tpl = BoundStepTemplate::build(
                        &compiled.projection.layout,
                        decoder,
                        target_plan,
                        precision,
                        selection.has_mask,
                        weights,
                        expert_bank,
                        per_layer,
                        state,
                        state_identity,
                        None,
                        &kv_index,
                        rotary,
                        ngram_tables,
                        &ngram_arenas,
                        &indexer_planes,
                        &slot.scratch,
                        &compiled.fused_plan,
                    )
                    .map_err(|e| {
                        SubmitError::Device(DeviceError::Execution(format!(
                            "step template build failed: {e:?}"
                        )))
                    })?;
                    slot.template = Some(tpl);
                    rebuilt_template = true;
                }
            }
        }
    }
    if rebuilt_template && !pin.is_trial() {
        rt.template_builds = rt.template_builds.saturating_add(1);
    }

    let first = Instant::now();
    let (submission, ring_guard) = {
        let rt_ref = &mut *rt;
        let slot = rt_ref.slots[slot_idx]
            .as_mut()
            .expect("selected scratch slot initialized above");
        let scratch_ref = &slot.scratch;
        let template = slot
            .template
            .as_mut()
            .expect("bound step template ensured above");
        let output_buffers = output_lease.as_ref().map(|lease| lease.buffers());
        let has_router_probe = matches!(
            source,
            StepSource::Rank(inputs) if inputs.router_probe.is_some()
        );
        let warm_snapshot_id = if !has_router_probe
            && !template.has_reservations()
            && template.reduction_count() == 0
            && queued_stored_reads.reads.is_empty()
        {
            Some(
                template
                    .resolve_warm_snapshot_id(scratch_ref, output_buffers)
                    .map_err(|e| {
                        SubmitError::Device(DeviceError::Execution(format!(
                            "step warm snapshot key failed: {e:?}"
                        )))
                    })?,
            )
        } else {
            None
        };
        let template_ref: &BoundStepTemplate = template;
        let fast_outcome = if let Some(snapshot_id) = warm_snapshot_id {
            match rt_ref.plan.try_execute_warm_replay(
                snapshot_id,
                run,
                |node_id| template_ref.formed_for_node(node_id),
                cancel,
            ) {
                Ok(result) => Ok((result, bind::StepRingGuard::empty())),
                Err(returned_run) => Err(returned_run),
            }
        } else {
            Err(run)
        };
        match fast_outcome {
            Ok(done) => done,
            Err(run) => loop {
                rt_ref.plan.clear_warm_replay_record();
                let reserved = template_ref.reserve_signals().map_err(|e| {
                    SubmitError::Device(DeviceError::Execution(format!(
                        "step ring signal reservation failed: {e:?}"
                    )))
                })?;
                let actions = reserved
                    .materialize_actions(scratch_ref, output_buffers)
                    .map_err(|e| {
                        SubmitError::Device(DeviceError::Execution(format!(
                            "step action binding failed: {e:?}"
                        )))
                    })?;
                let Some(group) = ledgers else {
                    if let Some(snapshot_id) = warm_snapshot_id {
                        rt_ref.plan.arm_warm_replay_record(snapshot_id);
                    }
                    reserved.guard.begin_submission();
                    break (
                        rt_ref.plan.execute_revalidated_with_collectives_async(
                            run,
                            actions,
                            template_ref.collective_bindings(wire),
                            dispatcher,
                            cancel,
                        ),
                        reserved.guard,
                    );
                };
                let prepared = rt_ref.plan.prepare(actions).map_err(|e| {
                    SubmitError::Device(DeviceError::Execution(format!(
                        "step prepare failed: {e:?}"
                    )))
                })?;
                let admitted = match prepared.into_warm_admitted() {
                    Ok(step) => seismic::kernel::AdmitStepOutcome::Admitted(step),
                    Err(prepared) => group.changes().change(|keeping| {
                        let tag = crate::memory::ledger::CommittedKind::Arena.owner_tag(group.owner());
                        prepared.admit_residual(group, tag, &keeping.claims())
                    }),
                };
                match admitted {
                    seismic::kernel::AdmitStepOutcome::Admitted(mut step) => {
                        if let Some(snapshot_id) = warm_snapshot_id {
                            step.arm_warm_replay_record(snapshot_id);
                        }
                        reserved.guard.begin_submission();
                        break (
                            step.execute_with_collectives_async(
                                run,
                                template_ref.collective_bindings(wire),
                                dispatcher,
                                cancel,
                            ),
                            reserved.guard,
                        );
                    }
                    seismic::kernel::AdmitStepOutcome::Pending(wake) => {
                        // Reservations must be free while waiting for another step.
                        drop(reserved);
                        let _wait = seismic::host_trace::phase(seismic::host_trace::Phase::SyncWait);
                        while !wake.wait(std::time::Duration::from_millis(50)) {
                            if cancel.is_some_and(|c| c.is_cancelled()) {
                                return Err(SubmitError::Device(DeviceError::Execution(
                                    "step cancelled while waiting for fenced retirement".to_owned(),
                                )));
                            }
                        }
                    }
                    seismic::kernel::AdmitStepOutcome::Short(short) => {
                        return Err(SubmitError::Device(DeviceError::Execution(format!(
                            "step residual admission refused: store={:?} constraint={:?} required={} over={}",
                            short.store, short.constraint, short.required, short.over
                        ))));
                    }
                }
            },
        }
    };
    let step_completion = match submission {
        Ok(step) => step,
        Err(err) => {
            // The runtime joins every accepted prefix before returning a
            // recoverable error. Never reinterpret a failed remote fence by
            // draining only the local device a second time.
            let failure = Err(crate::completion::step_error(err));
            let outcome = LandingOutcome::for_step(&failure);
            if outcome == LandingOutcome::Unfenced {
                for (table, _) in queued_stored_reads.reads.drain(..) {
                    table.abort("undrained stored table submission");
                }
                // No completion handle took ownership of the generation.
                std::mem::forget(pin.clone_pin());
                let lost = Arc::new(SharedOutcome::pending());
                lost.publish(failure.clone());
                rt.slots[slot_idx].as_mut().expect("issued scratch slot").last_in_flight =
                    Some(Arc::clone(&lost));
                *streamed_embedding = weights.embedding_table.is_streamed().then_some(lost);
            }
            return Err(SubmitError::Device(ring_guard.finish(failure).unwrap_err()));
        }
    };
    #[cfg(feature = "machine-line")]
    if let Some(domains) = execution_domains {
        seismic::host_trace::event("target_execution", "submit", || {
            let routed = compiled.projection.layout.blocks.iter().any(|block| matches!(
                block.ffn, Some(builder::FfnStageNodes::Routed(_) |
                    builder::FfnStageNodes::GeneralRouted(_) | builder::FfnStageNodes::Parallel(_))
            ));
            serde_json::json!({
                "family": compiled.trace_family.as_ref(),
                "generation": pin.generation_id().0,
                "actual_rows": input.actual_rows,
                "dispatch_rows": dispatch_rows,
                "code_digest": compiled.code_digest,
                "domains": domains,
                "routes": if routed { "unresolved" } else { "none" },
            }).to_string()
        });
    }
    let last = Instant::now();
    let (stored_reads, stored_read_releases) = queued_stored_reads.into_submitted();

    let actual_mode = step_completion.mode();
    let batch_submissions = step_completion.batch_submissions();
    if pin.is_trial() {
        tracing::debug!(
            generation_id = %pin.generation_id(),
            step_execution_mode = ?actual_mode,
            batch_submissions,
            "private trial submitted"
        );
    } else if rt.last_reported_mode != Some(actual_mode) {
        rt.last_reported_mode = Some(actual_mode);
        tracing::info!(
            target_program = "seismic",
            step_execution_mode = ?actual_mode,
            batch_submissions = batch_submissions,
            row_class = ?input.plan_key.row_class,
            actual_rows = input.actual_rows,
            step_generation = step_generation,
            generation_id = %pin.generation_id(),
            "step submission mode"
        );
    } else {
        tracing::debug!(
            target_program = "seismic",
            step_execution_mode = ?actual_mode,
            batch_submissions = batch_submissions,
            row_class = ?input.plan_key.row_class,
            actual_rows = input.actual_rows,
            step_generation = step_generation,
            generation_id = %pin.generation_id(),
            "step submitted"
        );
    }

    let projected_output_rows: Vec<usize> = (0..input.out_rows.len()).collect();

    let readout = if let Some(lease) = output_lease {
        let bufs = lease.buffers();
        let guard: Rc<dyn std::any::Any> = lease.clone();
        let features = match &bufs.features {
            Some(f) => GraphOutputTensor::with_lease_guard(f.clone(), Rc::clone(&guard)),
            None => GraphOutputTensor::standalone(
                rt.slots[slot_idx]
                    .as_ref()
                    .expect("selected scratch slot initialized above")
                    .scratch
                    .dummy_features
                    .clone(),
            ),
        };
        let logits = if demand.contains(Demand::LOGITS) {
            bufs.logits
                .as_ref()
                .map(|t| GraphOutputTensor::with_lease_guard(t.clone(), Rc::clone(&guard)))
        } else {
            None
        };
        let selected = if selection.mode == SelectionMode::RankMax {
            let maxima = bufs.selected_packed.as_ref().expect("rank maximum output");
            Some(GraphOutputTensor::with_lease_guard(maxima.clone(), Rc::clone(&guard)))
        } else if selection.mode.samples() {
            let packed = bufs
                .selected_packed
                .as_ref()
                .expect("selected_packed allocated for Demand::SELECT")
                .clone();
            let sampled_tokens = bufs
                .sampled_tokens
                .as_ref()
                .expect("sampled_tokens allocated for Demand::SELECT")
                .clone();
            let sampled_status = bufs
                .sampled_status
                .as_ref()
                .expect("sampled_status allocated for Demand::SELECT")
                .clone();
            Some(GraphOutputTensor::with_device_selection(
                packed,
                sampled_tokens,
                sampled_status,
                Rc::clone(&guard),
            ))
        } else {
            None
        };
        let token_rows = if selection.mode.samples() {
            match input.tokens {
                bind::TokenInputView::DeviceSelected { selected, .. } => Some(selected.clone()),
                bind::TokenInputView::Host(_) => bufs
                    .token_rows
                    .as_ref()
                    .map(|t| GraphOutputTensor::with_lease_guard(t.clone(), Rc::clone(&guard))),
            }
        } else {
            None
        };
        Some(TargetReadoutGraphResult {
            features,
            logits,
            selected,
            token_rows,
            window: 0,
            projected_output_rows,
        })
    } else {
        None
    };

    let pinned_completion = pin.clone_pin().attach_to_step_completion(step_completion);
    let submitted_slot = rt.slots[slot_idx].as_mut().expect("submitted scratch slot");
    let completion = StepCompletion::submit(
        waiter,
        pinned_completion,
        stored_read_releases,
        std::mem::take(&mut submitted_slot.scratch.conditioning),
        ring_guard,
    );
    let shared = completion.device.outcome();
    submitted_slot.last_in_flight = Some(Arc::clone(&shared));
    let router_captures = submitted_slot.scratch.router_captures();
    rt.last_slot = slot_idx;
    drop(rt);
    drop(pin);
    *streamed_embedding = weights.embedding_table.is_streamed().then_some(shared);

    Ok(StepExecutionOutcome {
        mode: actual_mode,
        completion,
        commits: CommitSpan { first, last },
        readout,
        device_selected_tokens,
        stored_reads,
        router_captures,
    })
}

impl crate::TargetProgram for DecoderProgram {
    type Submission = TargetSubmission;

    fn submit(
        &mut self,
        chain: Chain<ValidatedTargetLaunch>,
        pressure: &dyn Fn() -> Option<crate::domain::RunningPressure>,
    ) -> Result<Chain<Self::Submission>, super::ChainRefusal<Self::Submission>> {
        let _host_phase = seismic::host_trace::device_phase(seismic::host_trace::Phase::Plan, || self.device.device_id().to_string());
        let mut outcomes: Vec<StepExecutionOutcome> = Vec::with_capacity(chain.len());
        let mut step_error: Option<SubmitError> = None;

        // Preflight the entire chain BEFORE issuing link 0 so static/plan/state
        // failures refuse the whole chain cleanly with zero device side effects.
        if self.state_plan.is_none() && !self.geometry.blocks.is_empty() {
            return Err(super::ChainRefusal::Unsubmitted {
                error: SubmitError::Device(DeviceError::Execution(
                    "DecoderProgram::submit requires StateResourcePlan".into(),
                )),
                chain,
            });
        }

        let mut admitted_selections = Vec::with_capacity(chain.len());
        for launch in chain.iter() {
            let core = launch.core();
            let input = StepUploadView::from_launch(core);
            match input.admit_selection_with_masks(
                &self.geometry,
                &self.plan,
                core.batch().upload().masks,
            ) {
                Ok(sel) => {
                    admitted_selections.push(sel);
                }
                Err(err) => {
                    step_error = Some(SubmitError::Device(DeviceError::Execution(err)));
                    break;
                }
            }
        }
        if let Some(error) = step_error {
            return Err(super::ChainRefusal::Unsubmitted { error, chain });
        }

        let mut pins = Vec::with_capacity(chain.len());
        for (launch, &selection) in chain.iter().zip(&admitted_selections) {
            let core = launch.core();
            if let Some(state_plan) = &self.state_plan {
                if let Err(detail) = CachedState::refresh_from_store(
                    &mut self.cached_state,
                    &mut self.state_generation,
                    state_plan,
                    core.store(),
                    &self.geometry,
                ) {
                    step_error = Some(SubmitError::Device(DeviceError::Execution(detail)));
                    break;
                }
            }
            let input = StepUploadView::from_launch(core);
            let cached_shapes = match self.cached_state.as_ref() {
                Some(cached) => match cached
                    .shapes
                    .get_or_init(|| {
                        bind::workload::StateShapes::observe(
                            StepStateSource::Cached(cached),
                            &self.plan,
                            &self.geometry,
                        )
                        .map(Arc::new)
                    })
                    .as_ref()
                {
                    Ok(shapes) => Some(Arc::clone(shapes)),
                    Err(detail) => {
                        step_error =
                            Some(SubmitError::Device(DeviceError::Execution(detail.clone())));
                        break;
                    }
                },
                None => None,
            };
            match self.resolve_and_pin_step_plan(
                &input,
                selection,
                StepSource::Batch(core),
                cached_shapes,
                None,
                None,
            ) {
                Ok(pin) => pins.push(pin),
                Err(error) => {
                    step_error = Some(error);
                    break;
                }
            }
        }
        if let Some(error) = step_error {
            return Err(super::ChainRefusal::Unsubmitted { error, chain });
        }

        let has_stored_tables = self
            .ngram_tables
            .iter()
            .any(|entry| entry.as_ref().is_some_and(|bufs| bufs.stored.is_some()));

        for ((launch, selection), pin) in chain
            .iter()
            .zip(admitted_selections)
            .zip(pins)
        {
            if has_stored_tables {
                if let Some(prev) = outcomes.last_mut() {
                    if let Err(err) = prev.completion.result() {
                        step_error = Some(SubmitError::Device(err));
                        break;
                    }
                }
            }
            let core = launch.core();
            let input = StepUploadView::from_launch(core);
            let empty_state = StateBindings {
                kv_planes: Vec::new(),
                recurrent_arenas: Vec::new(),
                recurrent_slab_banks: 1,
                kv_cache_bytes: 0,
                recurrent_state_bytes: 0,
            };
            let state_source = if let Some(state_plan) = &self.state_plan {
                if let Err(detail) = CachedState::refresh_from_store(
                    &mut self.cached_state,
                    &mut self.state_generation,
                    state_plan,
                    core.store(),
                    &self.geometry,
                ) {
                    step_error = Some(SubmitError::Device(DeviceError::Execution(detail)));
                    break;
                }
                StepStateSource::Cached(
                    self.cached_state
                        .as_ref()
                        .expect("cached state refreshed above"),
                )
            } else {
                StepStateSource::Direct(&empty_state)
            };

            // Shrink only before this step snapshots placement. A refusal
            // follows the same ownership path as any other link failure.
            if let Some(StreamedExperts { bank, .. }) = &self.expert_bank {
                if let Err(detail) = bank.release_at_boundary(pressure) {
                    step_error = Some(SubmitError::Device(DeviceError::Execution(detail)));
                    break;
                }
            }

            self.step_counter = self.step_counter.saturating_add(1);
            let step_generation = self.step_counter;

            match execute_step_plan(
                self.device.backend(),
                &self.charges,
                self.ledgers.as_ref(),
                &self.geometry,
                &self.plan,
                pin,
                &input,
                selection,
                state_source,
                &self.rotary,
                &self.ngram_tables,
                &self.weights,
                &mut self.last_streamed_embedding_outcome,
                self.expert_bank.as_ref().map(|b| &b.bank),
                self.per_layer.as_ref(),
                core.batch().upload().masks,
                &self.waiter,
                step_generation,
                StepSource::Batch(core),
                None,
                None,
                CollectivePrecisionPolicy::DeterministicF32,
            ) {
                Ok(outcome) => outcomes.push(outcome),
                Err(err) => {
                    step_error = Some(err);
                    break;
                }
            }
        }

        let wrap_submission =
            |launch: ValidatedTargetLaunch, outcome: StepExecutionOutcome| {
                let (core, workspace) = launch.into_submission_parts();
                let boundary = core.boundary().cloned();
                TargetSubmission {
                    completion: outcome.completion,
                    launch: core,
                    workspace,
                    output: TargetOutput {
                        boundary,
                        readout: outcome.readout,
                        commits: outcome.commits,
                        stored_reads: outcome.stored_reads,
                        expert_step: None,
                        retained: Vec::new(),
                        cold_prep: false,
                    },
                    _device_selected_tokens: outcome.device_selected_tokens,
                }
            };

        if let Some(error) = step_error {
            if outcomes.is_empty() {
                return Err(super::ChainRefusal::Unsubmitted { error, chain });
            }
            let (first_launch, rest_launches) = chain.split_first();
            let mut launches_iter = std::iter::once(first_launch).chain(rest_launches);
            let mut outcomes_iter = outcomes.into_iter();
            let first_committed = wrap_submission(
                launches_iter
                    .next()
                    .expect("non-empty chain has first launch"),
                outcomes_iter
                    .next()
                    .expect("non-empty outcomes has first outcome"),
            );
            let mut committed = Chain::one(first_committed);
            for outcome in outcomes_iter {
                let launch = launches_iter
                    .next()
                    .expect("one launch per committed outcome");
                committed.push(wrap_submission(launch, outcome));
            }
            let unsubmitted: Vec<ValidatedTargetLaunch> = launches_iter.collect();
            return Err(super::ChainRefusal::Partial {
                error,
                committed,
                unsubmitted,
            });
        }

        let mut outcomes_iter = outcomes.into_iter();
        Ok(chain.map(|launch| {
            let outcome = outcomes_iter
                .next()
                .expect("one execution outcome per launch in chain");
            wrap_submission(launch, outcome)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_batching::{ClassLimits, Demand, LaunchClass};
    use magnitude_family_contracts::{
        ActivationDType, ActivationFunction, Block, Decoder, DenseFfn, EmbeddingScale, EntryForm,
        ExitForm, ExitNorm, FeedForwardUp, InputNorm, Operator, OutputForm, ResidualForm, RmsNorm,
        ShortConv, Sublayer, WeightDescriptor,
    };

    fn weight(name: &str, shape: &[u64]) -> WeightDescriptor {
        WeightDescriptor {
            name: name.into(),
            shape: shape.to_vec(),
            transforms: Vec::new(),
        }
    }

    #[test]
    fn kimi_delta_bank_contract_preserves_window_state_and_channel_tape() {
        let mut decoder = crate::planning::fixtures::glm_slice_fixture_definition().decoder;
        decoder.activation_dtype = ActivationDType::BF16;
        let (regions, _) = super::recurrent_bank_contract(&decoder, None);
        let [window, state, tape] = regions.as_slice() else {
            panic!("one KimiDelta bank needs its window, state and tape");
        };
        assert_eq!(window.element, seismic::Element::bf16());
        assert_eq!(window.row_shape, [4, 3 * 512]);
        assert_eq!(state.element, seismic::Element::f32());
        assert_eq!(state.row_shape, [4, 128, 128]);
        assert_eq!(tape.element, seismic::Element::f32());
        assert_eq!(tape.row_shape, [1, 3 * 512]);
    }

    fn minimal_decoder(blocks: usize, residual: ResidualForm) -> Decoder {
        let hidden = 256u64;
        let vocab = 1024u64;
        let inter = 512u64;
        let conv_width = 4u64;

        let make_block = |i: usize| Block {
            transition: None,
            sublayers: vec![
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight(&format!("b{i}.sc_norm"), &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::ShortConv(Box::new(ShortConv {
                        channels: hidden,
                        width: conv_width,
                        input_gate: weight(&format!("b{i}.sc_b"), &[hidden, hidden]),
                        value: weight(&format!("b{i}.sc_x"), &[hidden, hidden]),
                        output_gate: weight(&format!("b{i}.sc_c"), &[hidden, hidden]),
                        convolution: weight(&format!("b{i}.sc_conv"), &[hidden, conv_width]),
                        output: weight(&format!("b{i}.sc_out"), &[hidden, hidden]),
                    })),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight(&format!("b{i}.ffn_norm"), &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::DenseFfn(Box::new(DenseFfn {
                        intermediate: inter,
                        up: FeedForwardUp::Gated {
                            gate: weight(&format!("b{i}.gate"), &[inter, hidden]),
                            up: weight(&format!("b{i}.up"), &[inter, hidden]),
                            activation: ActivationFunction::Silu,
                            limit: None,
                        },
                        down: weight(&format!("b{i}.down"), &[hidden, inter]),
                    })),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
            ],
        };

        Decoder {
            activation_dtype: ActivationDType::F16,
            hidden,
            vocabulary: vocab,
            context_limit: 2048,
            residual,
            entry: EntryForm {
                embedding: weight("embed", &[vocab, hidden]),
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks: (0..blocks).map(make_block).collect(),
            exit: ExitForm {
                norm: ExitNorm::Rms(RmsNorm {
                    weight: weight("out_norm", &[hidden]),
                    epsilon: 1e-6,
                }),
                output: weight("lm_head", &[vocab, hidden]),
                softcap: None,
                unpadded_vocabulary: None,
            },
        }
    }

    #[test]
    fn experiment_history_keeps_binding_guards() {
        use super::bind::{DomainTablePack, HistoryDomainsView};
        use seismic::measure::pricing::ObservedHistory;
        let at = |tokens: i32, columns| {
            let mut table = DomainTablePack::with_capacity(0, 1);
            table.push_row(tokens - 1, &[[0, tokens - 1]], [0, 1]);
            let (segments, primary) = HistoryDomainsView::Packed(&[table])
                .geometry(0, 1, columns).unwrap();
            assert_eq!(primary.at(0, 1), Some(tokens as u32));
            let observed = ObservedHistory { primary, picked: None };
            super::TargetWorkload {
                experts: None, state: None, dispatch_rows: 1, out_rows: 1, feature_rows: 0, select_rows: 1,
                mask_count: 0, has_mask: false, overlay_rows: Vec::new(), recurrent_slots: 1,
                visible_segments: vec![segments],
                history: super::HistoryInput::Observed([(0, observed)].into()),
                scan_visits: super::ScanVisitsInput::Observed(BTreeMap::new()),
            }
        };
        let mut first = at(4096, 16);
        let mut next = at(4097, 16);
        let mut wider = at(4097, 32);
        assert_ne!(first, next, "ranked selection consumes exact visits");
        assert!(first.same_binding(&next));
        assert!(!first.same_binding(&wider));

        // One real attention DAG must price its history reader at the
        // current point, even when the same input projection is retained.
        use crate::planning::fixtures::{fixture_definition, fixture_manifest, LIMITS};
        let mut definition = fixture_definition();
        definition.decoder.context_limit = 8192;
        let load = crate::ModelLoadPlan::derive(
            &fixture_manifest(&definition), &definition,
            crate::ComponentSelection { head: false, vision: false },
            seismic::Layout::Rows16, crate::PlannedMethod::Plain, LIMITS,
        ).unwrap();
        let programs = load.program_plan(&definition, magnitude_state::KvCodec::Dense).unwrap();
        let plan = programs.target();
        let class = RowClass::Decode { segments: 16 };
        let mut key = CompiledPlanKey::unmasked(
            plan, StepPlanKey::new(class, Demand::SELECT), &crate::ResolvedNumericalProfile::standard().contract(),
        );
        let projection = TargetStepInputs::build(
            DeviceId(0), &definition.decoder, plan, bind::RegionWeights::Planned(&load),
            None, &key, false, None,
        ).unwrap();
        let mut visits = |work: &TargetWorkload| {
            key.workload = Some(work.clone());
            TargetStepSource::valuation(&key, &projection.layout, &projection.graph)
        };
        let current = visits(&first).unwrap();
        let later = visits(&next).unwrap();
        assert_eq!(current.len(), 1);
        let reader = *current.keys().next().unwrap();
        assert_eq!(current[&reader].primary.at(0, 1), Some(4096));
        assert_eq!(later[&reader].primary.at(0, 1), Some(4097));
        first.parameterize_history();
        assert!(visits(&first).is_none());
        assert!(!first.same_binding(&next));
        assert_ne!(first, next, "a priced plan cannot enter a runtime family");
        next.parameterize_history();
        wider.parameterize_history();
        assert_eq!(first, next);
        assert_ne!(first, wider);
    }

    #[test]
    #[ignore = "opens live CPU device via Devices::discover; run under mrig"]
    fn decode_consecutive_steps_reuse_generation_and_reselect_on_binding_change() {
        use super::bind::{DomainTablePack, HistoryDomainsView};
        use crate::planning::fixtures::{fixture_definition, fixture_manifest, LIMITS};
        use magnitude_family_contracts::{SublayerIndex, WeightKind, WeightRole, WeightScope};
        use seismic::measure::pricing::ObservedHistory;
        use seismic::{BackendName, Charges, Devices, Element, Tensor};

        let mut definition = fixture_definition();
        definition.decoder.context_limit = 16384;
        let load = crate::ModelLoadPlan::derive(
            &fixture_manifest(&definition),
            &definition,
            crate::ComponentSelection {
                head: false,
                vision: false,
            },
            seismic::Layout::Rows16,
            crate::PlannedMethod::Plain,
            LIMITS,
        )
        .unwrap();
        let programs = load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        let plan = programs.target().clone();
        let decoder = definition.decoder.clone();

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU device");
        assert!(
            !device.is_step_experiment(),
            "test must exercise normal non-experiment Optimize serving"
        );
        let charges = Charges::tally(&device);
        let precision = crate::ResolvedNumericalProfile::standard().contract();
        let catalog = TargetCatalog::with_precision(device.clone(), precision.clone())
            .expect("prepare catalog");

        let elem = Element::bf16();
        let mut next_id = state::WEIGHT_ALLOC_ID_BASE;
        let mut mk = |dims: &[u64]| -> WeightBinding {
            let elems: usize = dims.iter().map(|&d| d as usize).product();
            let bytes = vec![0u8; elems * 2];
            let t = Tensor::from_host(&charges, elem, dims, &bytes).expect("alloc weight");
            WeightBinding::from_tensors(&t, None, None, &mut next_id)
        };

        let hidden = decoder.hidden;
        let vocab = decoder.vocabulary;
        let width = 64u64;
        let features = 128u64;
        let mut sublayers = HashMap::new();
        let attn_scope = WeightScope::TargetSublayer(SublayerIndex {
            block: 0,
            sublayer: 0,
        });
        for (kind, dims) in [
            (WeightKind::InputNorm, vec![hidden]),
            (WeightKind::QueryGate, vec![2 * 2 * width, hidden]),
            (WeightKind::QueryNorm, vec![width]),
            (WeightKind::Key, vec![width, hidden]),
            (WeightKind::Value, vec![width, hidden]),
            (WeightKind::KeyNorm, vec![width]),
            (WeightKind::AttentionOutput, vec![hidden, 2 * width]),
        ] {
            sublayers.insert(
                WeightRole {
                    scope: attn_scope,
                    kind,
                },
                mk(&dims),
            );
        }
        let ffn_scope = WeightScope::TargetSublayer(SublayerIndex {
            block: 0,
            sublayer: 1,
        });
        for (kind, dims) in [
            (WeightKind::InputNorm, vec![hidden]),
            (WeightKind::DenseGate, vec![features, hidden]),
            (WeightKind::DenseUp, vec![features, hidden]),
            (WeightKind::DenseDown, vec![hidden, features]),
        ] {
            sublayers.insert(
                WeightRole {
                    scope: ffn_scope,
                    kind,
                },
                mk(&dims),
            );
        }
        let weights = TargetWeights {
            embedding: mk(&[vocab, hidden]),
            embedding_table: EmbeddingTable::whole(),
            entry_norm: None,
            blocks: Vec::new(),
            sublayers,
            output_norm: Some(mk(&[hidden])),
            output: state::OutputWeights::Packed(mk(&[vocab, hidden])),
            stream_views: HashMap::new(),
            total_weight_bytes: 0,
        };

        let mut program = DecoderProgram::from_weights(
            catalog,
            weights,
            decoder,
            plan.clone(),
            None,
            DeviceId(0),
        )
        .expect("construct attention DecoderProgram");

        let state_shapes = Arc::new(super::bind::workload::StateShapes::dense_attention_block0(
            16384,
            1,
            width,
            width / 4,
        ));
        let make_key = |tokens: i32, columns: usize| {
            let mut table = DomainTablePack::with_capacity(0, 1);
            table.push_row(tokens - 1, &[[0, tokens - 1]], [0, 1]);
            let (segments, primary) = HistoryDomainsView::Packed(&[table])
                .geometry(0, 1, columns)
                .unwrap();
            assert_eq!(primary.at(0, 1), Some(tokens as u32));
            let class = RowClass::Decode { segments: columns };
            let mut key = CompiledPlanKey::unmasked(
                &plan,
                StepPlanKey::new(class, Demand::SELECT),
                &precision,
            );
            key.workload = Some(super::TargetWorkload {
                experts: None,
                state: Some(Arc::clone(&state_shapes)),
                dispatch_rows: 1,
                out_rows: 1,
                feature_rows: 0,
                select_rows: 1,
                mask_count: 0,
                has_mask: false,
                overlay_rows: Vec::new(),
                recurrent_slots: 1,
                visible_segments: vec![segments],
                history: super::HistoryInput::Observed(
                    [(0, ObservedHistory { primary, picked: None })].into(),
                ),
                scan_visits: super::ScanVisitsInput::Observed(BTreeMap::new()),
            });
            key
        };

        // Consecutive decode steps 4096 -> 4097 -> 4098 revalue via retained
        // admissions and reuse the exact same compiled generation & code digest.
        let fam_4096 = program
            .ensure_compiled_plan(&make_key(4096, 16), None)
            .expect("compile at kv_len = 4096");
        let gen_4096 = program
            .generation_registry
            .active_generation_id(&fam_4096)
            .expect("active generation at 4096");

        let fam_4097 = program
            .ensure_compiled_plan(&make_key(4097, 16), None)
            .expect("revalue at kv_len = 4097");
        let fam_4098 = program
            .ensure_compiled_plan(&make_key(4098, 16), None)
            .expect("revalue at kv_len = 4098");
        assert_eq!(
            program
                .generation_registry
                .active_generation_id(&fam_4097)
                .expect("active generation at 4097"),
            gen_4096
        );
        assert_eq!(
            program
                .generation_registry
                .active_generation_id(&fam_4098)
                .expect("active generation at 4098"),
            gen_4096
        );

        // Crossing a real binding/segment-width boundary (segments 16 -> 32)
        // must compile a distinct generation (never false reuse).
        let fam_wider = program
            .ensure_compiled_plan(&make_key(4098, 32), None)
            .expect("compile on segment width boundary");
        let gen_wider = program
            .generation_registry
            .active_generation_id(&fam_wider)
            .expect("active generation at segments = 32");
        assert_ne!(
            gen_wider, gen_4096,
            "crossing binding/segment width boundary must never reuse old generation"
        );
    }

    #[test]
    fn supports_decoder_accepts_standard_single_residual_transformer() {
        let decoder = minimal_decoder(2, ResidualForm::Single);
        let support = supports_decoder(&decoder).expect("standard decoder must be supported");
        assert_eq!(support.block_count, 2);
        assert_eq!(support.hidden, 256);
        assert_eq!(support.vocabulary, 1024);
        assert!(support.has_short_conv);
        assert!(support.has_dense_ffn);
        assert!(!support.has_routed_ffn);
    }

    #[test]
    fn supports_decoder_rejects_block_attention_without_stack_inputs() {
        let decoder = minimal_decoder(
            2,
            ResidualForm::BlockAttention {
                block_size: 2,
                norm_epsilon: 1e-6,
                normalize_values: false,
            },
        );
        let err = supports_decoder(&decoder).expect_err("block-attention must fail closed");
        assert!(matches!(
            err,
            UnsupportedModel::UnsupportedResidualForm {
                form: "block-attention"
            }
        ));
    }

    #[test]
    fn row_class_distinguishes_decode_verify_and_prefill() {
        let limits = ClassLimits {
            rows: 512,
            segments: 64,
            slots: 16,
        };
        let decode = LaunchClass::covering(1, 2, Demand::LOGITS, limits).unwrap();
        let verify = LaunchClass::covering(4, 2, Demand::LOGITS, limits).unwrap();
        let prefill = LaunchClass::covering(64, 4, Demand::LOGITS, limits).unwrap();

        assert!(RowClass::from_launch_class(decode).is_decode());
        assert!(RowClass::from_launch_class(verify).is_verify());
        assert!(RowClass::from_launch_class(prefill).is_prefill());

        // A short turn and a different prompt in the same bucket use the
        // same backing dimensions. Direct issue still slices to live rows.
        for (actual, capacity) in [(20, 32), (31, 32), (33, 64), (62, 64)] {
            let launch = LaunchClass::covering(actual, 1, Demand::LOGITS, limits).unwrap();
            let class = RowClass::from_launch_class(launch);
            assert_eq!(class, RowClass::Prefill { rows: capacity, segments: 1 });
            assert_eq!(
                bind::resolve_dispatch_rows(class, actual, RowDispatchMode::Direct),
                Ok(actual),
            );
        }
    }

    #[test]
    fn supports_target_plan_admits_parallel_ffn_and_nonresident_expert_bank() {
        use crate::planning::{Placer, RecordTensor, RecordTensors, RegionWords};
        use crate::{
            BankBinding, DenseBranchBinding, EmbeddingBinding, ExpertScales,
            FeedForwardProgramSlot, GeneralRoutedBinding, GeneralRoutedScales, GeneralRoutedShape,
            MixerProgramSlot, ParallelBinding, ReadoutBinding, ReadoutHead, RoutedBinding,
            ShortConvBinding, ShortConvShape, SublayerTail, TargetBlockProgramSlot,
            TargetProgramPlan,
        };
        use magnitude_family_contracts::{
            Branch, BranchOutput, ExpertSelection, RouteNormalization, RoutedFfn, Router,
            RouterInput, ScoreFunction, SharedExpert, SharedExpertGate,
        };
        use seismic::{DType, Element};

        let hidden = 256u64;
        let inter = 512u64;
        let experts = 8u64;
        let selected = 2u64;
        let f16 = Element::f16();

        // 1. Parallel FFN (`DenseBesideRouted`)
        let routed_op = RoutedFfn {
            experts,
            selected,
            intermediate: inter,
            router: Router {
                input: RouterInput::Operator,
                weight: weight("b0.p_router", &[experts, hidden]),
                score: ScoreFunction::Softmax,
                selection: ExpertSelection::TopK { bias: None },
                media_bias: None,
                normalization: RouteNormalization::Sum,
                scale: 1.0,
            },
            expert_up: FeedForwardUp::Gated {
                gate: weight("b0.p_egate", &[experts, inter, hidden]),
                up: weight("b0.p_eup", &[experts, inter, hidden]),
                activation: ActivationFunction::Silu,
                limit: None,
            },
            expert_down: weight("b0.p_edown", &[experts, hidden, inter]),
            expert_scale: None,
            shared: None,
            latent: None,
            expert_output_norm: None,
            input_basis: None,
        };
        let gr_shape = GeneralRoutedShape::of(hidden, &routed_op)
            .expect("valid GeneralRoutedShape for parallel branch");

        let mut p_decoder = minimal_decoder(1, ResidualForm::Single);
        p_decoder.blocks[0].sublayers[1] = Sublayer {
            input: InputNorm::None,
            op: Operator::Parallel(vec![
                Branch {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight("b0.p_dense_in", &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::DenseFfn(Box::new(DenseFfn {
                        intermediate: inter,
                        up: FeedForwardUp::Gated {
                            gate: weight("b0.p_gate", &[inter, hidden]),
                            up: weight("b0.p_up", &[inter, hidden]),
                            activation: ActivationFunction::Silu,
                            limit: None,
                        },
                        down: weight("b0.p_down", &[hidden, inter]),
                    })),
                    output: BranchOutput::Norm(RmsNorm {
                        weight: weight("b0.p_dense_out", &[hidden]),
                        epsilon: 1e-6,
                    }),
                },
                Branch {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight("b0.p_routed_in", &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::RoutedFfn(Box::new(routed_op)),
                    output: BranchOutput::Norm(RmsNorm {
                        weight: weight("b0.p_routed_out", &[hidden]),
                        epsilon: 1e-6,
                    }),
                },
            ]),
            post_conv: None,
            output: OutputForm::PostNorm(RmsNorm {
                weight: weight("b0.p_post_norm", &[hidden]),
                epsilon: 1e-6,
            }),
        };

        let mixer = MixerProgramSlot::ShortConv(ShortConvBinding {
            shape: ShortConvShape {
                hidden,
                channels: hidden,
                convolution_width: 4,
            },
            norm: f16,
            input_gate: f16,
            output_gate: f16,
            value: f16,
            output: f16,
            activation: f16,
            tail: SublayerTail::Residual,
        });
        let parallel_ffn = FeedForwardProgramSlot::Parallel(ParallelBinding {
            hidden,
            dense: DenseBranchBinding {
                features: inter,
                norm: f16,
                gate: f16,
                up: f16,
                down: f16,
                activation: f16,
                function: 0,
                limit: None,
            },
            routed: GeneralRoutedBinding {
                shape: gr_shape,
                norm: f16,
                router_norm: f16,
                router: f16,
                expert_gate: Some(f16),
                expert_up: f16,
                expert_down: f16,
                shared: None,
                latent: None,
                expert_output_norm: None,
                shared_output_norm: None,
                activation: f16,
                tail: SublayerTail::Residual,
                scales: GeneralRoutedScales::default(),
                plain_input: false,
            },
            norm: f16,
            scaled: false,
        });
        let p_plan = TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            vec![TargetBlockProgramSlot::new(mixer, Some(parallel_ffn))],
            ReadoutBinding {
                norm: f16,
                head: ReadoutHead::Packed {
                    weight: f16,
                    weight_scale: 0,
                },
                activation: f16,
            },
            None,
            None,
            DType::F16,
        );
        let p_sup = supports_target_plan(&p_decoder, &p_plan)
            .expect("Parallel FFN plan must be admitted");
        assert!(p_sup.has_parallel_ffn);
        let (_g, p_layout) = build_target_step_graph(
            DeviceId(0),
            &p_decoder,
            &p_plan,
            None,
            RowClass::Decode { segments: 1 },
            Demand::ALL,
            true,
        )
        .expect("Parallel FFN step graph must build");
        assert!(matches!(
            p_layout.blocks[0].ffn,
            Some(FfnStageNodes::Parallel(_))
        ));

        // 2. Nonresident (streamed) ExpertBank on Routed FFN
        let mut r_decoder = minimal_decoder(1, ResidualForm::Single);
        r_decoder.blocks[0].sublayers[1] = Sublayer {
            input: InputNorm::Rms(RmsNorm {
                weight: weight("b0.moe_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            op: Operator::RoutedFfn(Box::new(RoutedFfn {
                experts,
                selected,
                intermediate: inter,
                router: Router {
                    input: RouterInput::Operator,
                    weight: weight("b0.router", &[experts, hidden]),
                    score: ScoreFunction::Softmax,
                    selection: ExpertSelection::TopK { bias: None },
                    media_bias: None,
                    normalization: RouteNormalization::Sum,
                    scale: 1.0,
                },
                expert_up: FeedForwardUp::Gated {
                    gate: weight("b0.egate", &[experts, inter, hidden]),
                    up: weight("b0.eup", &[experts, inter, hidden]),
                    activation: ActivationFunction::Silu,
                    limit: None,
                },
                expert_down: weight("b0.edown", &[experts, hidden, inter]),
                expert_scale: None,
                shared: Some(SharedExpert {
                    intermediate: inter,
                    up: FeedForwardUp::Gated {
                        gate: weight("b0.sgate", &[inter, hidden]),
                        up: weight("b0.sup", &[inter, hidden]),
                        activation: ActivationFunction::Silu,
                        limit: None,
                    },
                    down: weight("b0.sdown", &[hidden, inter]),
                    gate: SharedExpertGate::Sigmoid(weight("b0.srouter", &[hidden])),
                    output_norm: None,
                }),
                latent: None,
                expert_output_norm: None,
                input_basis: None,
            })),
            post_conv: None,
            output: OutputForm::Residual,
        };
        let routed_slot = FeedForwardProgramSlot::Routed(RoutedBinding {
            hidden,
            experts,
            local_experts: experts,
            selected,
            features: inter,
            shared: inter,
            normalize_selected: true,
            norm: f16,
            router: f16,
            expert_gate: f16,
            expert_up: f16,
            expert_down: f16,
            shared_gate: f16,
            shared_up: f16,
            shared_down: f16,
            activation: f16,
            scales: ExpertScales::default(),
        });
        let bank = BankBinding {
            cpu_site: false,
            record: RecordTensors {
                gate: Some(RecordTensor {
                    source: f16,
                    resident: f16,
                    matrix: [inter, hidden],
                }),
                up: RecordTensor {
                    source: f16,
                    resident: f16,
                    matrix: [inter, hidden],
                },
                down: RecordTensor {
                    source: f16,
                    resident: f16,
                    matrix: [hidden, inter],
                },
            },
            records: 4,
            experts,
            selected,
            staging: 2,
            round_records: 2,
            widest: experts,
            window_slots: 1,
            window_rounds: 1,
            conveyor: 2,
            tier: 0,
            resident: false,
            placer: Placer::Bank,
            words: RegionWords {
                choices: selected,
                rounds: 1,
                flight: 2,
                sites: 1,
            },
        };
        let r_slot = TargetBlockProgramSlot::new(mixer, Some(routed_slot))
            .with_bank(bank)
            .expect("attach nonresident bank");
        let r_plan = TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            vec![r_slot],
            ReadoutBinding {
                norm: f16,
                head: ReadoutHead::Packed {
                    weight: f16,
                    weight_scale: 0,
                },
                activation: f16,
            },
            None,
            None,
            DType::F16,
        );
        let r_sup = supports_target_plan(&r_decoder, &r_plan)
            .expect("nonresident ExpertBank must be admitted");
        assert!(r_sup.has_routed_ffn);
        let (_rg, r_layout) = build_target_step_graph(
            DeviceId(0),
            &r_decoder,
            &r_plan,
            None,
            RowClass::Decode { segments: 1 },
            Demand::ALL,
            true,
        )
        .expect("nonresident ExpertBank decode step graph must build");
        assert!(matches!(
            r_layout.blocks[0].ffn,
            Some(FfnStageNodes::Routed(_))
        ));

        let (_rg_pre, r_layout_pre) = build_target_step_graph(
            DeviceId(0),
            &r_decoder,
            &r_plan,
            None,
            RowClass::Prefill {
                rows: 64,
                segments: 4,
            },
            Demand::ALL,
            false,
        )
        .expect("nonresident ExpertBank prefill step graph must build");
        assert!(matches!(
            r_layout_pre.blocks[0].ffn,
            Some(FfnStageNodes::Routed(_))
        ));
    }

    #[test]
    fn resolve_dispatch_rows_slices_direct_and_keeps_cuda_graph_capacity_stable() {
        use super::bind::resolve_dispatch_rows;

        let prefill = RowClass::Prefill {
            rows: 2048,
            segments: 8,
        };
        let verify = RowClass::Verify {
            rows: 16,
            segments: 4,
        };
        let decode = RowClass::Decode { segments: 1 };

        // Direct execution dispatches exact active rows (never padded 2048 for 1384).
        assert_eq!(
            resolve_dispatch_rows(prefill, 1384, RowDispatchMode::Direct),
            Ok(1384)
        );
        assert_eq!(
            resolve_dispatch_rows(prefill, 512, RowDispatchMode::Direct),
            Ok(512)
        );
        assert_eq!(
            resolve_dispatch_rows(prefill, 2048, RowDispatchMode::Direct),
            Ok(2048)
        );
        assert_eq!(
            resolve_dispatch_rows(verify, 5, RowDispatchMode::Direct),
            Ok(5)
        );
        assert_eq!(
            resolve_dispatch_rows(decode, 1, RowDispatchMode::Direct),
            Ok(1)
        );

        // CUDA Graph capture/replay stays capacity-stable so graphs never invalidate.
        assert_eq!(
            resolve_dispatch_rows(prefill, 1384, RowDispatchMode::CudaGraphCaptured),
            Ok(2048)
        );
        assert_eq!(
            resolve_dispatch_rows(verify, 5, RowDispatchMode::CudaGraphCaptured),
            Ok(16)
        );
        assert_eq!(
            resolve_dispatch_rows(decode, 1, RowDispatchMode::CudaGraphCaptured),
            Ok(1)
        );

        // Invalid actual_rows (0 or > capacity) must fail closed in BOTH modes.
        for mode in [RowDispatchMode::Direct, RowDispatchMode::CudaGraphCaptured] {
            assert!(resolve_dispatch_rows(prefill, 0, mode).is_err());
            assert!(resolve_dispatch_rows(prefill, 2049, mode).is_err());
            assert!(resolve_dispatch_rows(verify, 0, mode).is_err());
            assert!(resolve_dispatch_rows(verify, 17, mode).is_err());
            assert!(resolve_dispatch_rows(decode, 0, mode).is_err());
            assert!(resolve_dispatch_rows(decode, 2, mode).is_err());
        }
    }

    #[test]
    fn state_space_mamba2_plan_graph_and_cpu_execution() {
        use crate::{
            EmbeddingBinding, MixerProgramSlot, ReadoutBinding, ReadoutHead, StateSpaceBinding,
            StateSpaceScales, StateSpaceShape, TargetBlockProgramSlot, TargetProgramPlan,
        };
        use magnitude_family_contracts::{
            InputNorm, Operator, OutputForm, ResidualForm, RmsNorm, StateSpace, Sublayer,
            SublayerIndex, WeightKind, WeightRole, WeightScope,
        };
        use magnitude_state::ComponentSpec;
        use seismic::{BackendName, Charges, DType, Devices, Element, Tensor};

        let hidden = 64u64;
        let heads = 4u64;
        let head_width = 16u64;
        let state_dim = 32u64;
        let groups = 2u64;
        let conv_width = 4u64;
        let norm_group = 32u64; // 2 heads per norm group => G=2, U=2, P=16
        let vocab = 32u64;

        let shape = StateSpaceShape {
            hidden,
            heads,
            head_width,
            state: state_dim,
            groups,
            convolution_width: conv_width,
            norm_heads: norm_group / head_width,
        };
        let proj_width = shape.projection_width();
        let channels = shape.channels();
        let inner = shape.inner();
        let tape_width = shape.tape_width();

        let mut decoder = minimal_decoder(1, ResidualForm::Single);
        decoder.hidden = hidden;
        decoder.vocabulary = vocab;
        decoder.blocks[0].sublayers = vec![Sublayer {
            input: InputNorm::Rms(RmsNorm {
                weight: weight("b0.ssm_in_norm", &[hidden]),
                epsilon: 1e-5,
            }),
            op: Operator::StateSpace(Box::new(StateSpace {
                heads,
                head_width,
                state: state_dim,
                groups,
                convolution_width: conv_width,
                norm_group,
                projection: weight("b0.ssm_proj", &[proj_width, hidden]),
                convolution: weight("b0.ssm_conv", &[channels, conv_width]),
                convolution_bias: weight("b0.ssm_conv_bias", &[channels]),
                decay: weight("b0.ssm_decay", &[heads]),
                time_bias: weight("b0.ssm_time_bias", &[heads]),
                skip: weight("b0.ssm_skip", &[heads]),
                norm: RmsNorm {
                    weight: weight("b0.ssm_norm", &[inner]),
                    epsilon: 1e-5,
                },
                output: weight("b0.ssm_out", &[hidden, inner]),
            })),
            post_conv: None,
            output: OutputForm::Residual,
        }];

        let f16 = Element::f16();
        let binding = StateSpaceBinding {
            shape,
            norm: f16,
            projection: f16,
            output: f16,
            activation: f16,
            scales: StateSpaceScales::default(),
        };
        let plan = TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            vec![TargetBlockProgramSlot::new(
                MixerProgramSlot::StateSpace(binding),
                None,
            )],
            ReadoutBinding {
                norm: f16,
                head: ReadoutHead::Packed {
                    weight: f16,
                    weight_scale: 0,
                },
                activation: f16,
            },
            None,
            None,
            DType::F16,
        );

        let support = supports_target_plan(&decoder, &plan)
            .expect("valid Mamba-2 StateSpace plan must be admitted");
        assert!(support.has_state_space);
        assert_eq!(
            block_recurrent_slots(&decoder),
            vec![BlockRecurrentSlots::StateSpace {
                window: 0,
                state: 1,
                tape: 2,
            }]
        );

        // Reject invalid state width (not multiple of 32).
        let mut bad_decoder = decoder.clone();
        if let Operator::StateSpace(ref mut ss) = bad_decoder.blocks[0].sublayers[0].op {
            ss.state = 16;
        }
        assert!(supports_decoder(&bad_decoder).is_err());

        // Build step graph + region specs + scratch buffers and verify 4-node StateSpace stage.
        let (unfused_graph, _scratch_specs, layout) = build_target_step_graph_with_specs(
            DeviceId(0),
            &decoder,
            &plan,
            None,
            RowClass::Decode { segments: 1 },
            Demand::LOGITS | Demand::SELECT,
            SelectionMode::default_for(
                &plan,
                RowClass::Decode { segments: 1 },
                Demand::LOGITS | Demand::SELECT,
            ),
            0,
            &[],
            false,
        )
        .expect("StateSpace step graph must build");
        assert!(matches!(
            layout.blocks[0].mixer,
            MixerStageNodes::StateSpace(_)
        ));

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU device");
        let charges = Charges::tally(&device);

        let f32_to_f16_bits = |val: f32| -> u16 {
            let bits = val.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let mant = bits & 0x007F_FFFF;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7C00
            } else {
                sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
            }
        };
        let f16_bytes = |n: usize, val: f32| -> Vec<u8> {
            let bits = f32_to_f16_bits(val).to_le_bytes();
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                out.extend_from_slice(&bits);
            }
            out
        };
        let f32_bytes = |n: usize, val: f32| -> Vec<u8> {
            let bits = val.to_le_bytes();
            let mut out = Vec::with_capacity(n * 4);
            for _ in 0..n {
                out.extend_from_slice(&bits);
            }
            out
        };

        let mut next_id = state::WEIGHT_ALLOC_ID_BASE;
        let mk_f16 = |dims: &[u64], val: f32, next_id: &mut u64| -> WeightBinding {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let t = Tensor::from_host(&charges, f16, dims, &f16_bytes(n, val))
                .expect("alloc f16 weight");
            WeightBinding::from_tensors(&t, None, None, next_id)
        };
        let mk_f32 = |dims: &[u64], val: f32, next_id: &mut u64| -> WeightBinding {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let t = Tensor::from_host(&charges, Element::f32(), dims, &f32_bytes(n, val))
                .expect("alloc f32 weight");
            WeightBinding::from_tensors(&t, None, None, next_id)
        };

        let mut emb_bytes = Vec::with_capacity((vocab * hidden) as usize * 2);
        for tok in 0..vocab {
            let val = 0.05 * (tok as f32 + 1.0);
            let bits = f32_to_f16_bits(val).to_le_bytes();
            for _ in 0..hidden {
                emb_bytes.extend_from_slice(&bits);
            }
        }
        let emb_t = Tensor::from_host(&charges, f16, &[vocab, hidden], &emb_bytes)
            .expect("alloc embedding");
        let embedding = WeightBinding::from_tensors(&emb_t, None, None, &mut next_id);

        let scope = WeightScope::TargetSublayer(SublayerIndex {
            block: 0,
            sublayer: 0,
        });
        let mut sublayers = HashMap::new();
        let mut insert = |kind: WeightKind, w: WeightBinding| {
            sublayers.insert(WeightRole { scope, kind }, w);
        };
        insert(WeightKind::InputNorm, mk_f16(&[hidden], 1.0, &mut next_id));
        insert(
            WeightKind::StateSpaceProjection,
            mk_f16(&[proj_width, hidden], 0.05, &mut next_id),
        );
        insert(
            WeightKind::RecurrentConvolution,
            mk_f32(&[channels, conv_width], 0.25, &mut next_id),
        );
        insert(
            WeightKind::RecurrentConvolutionBias,
            mk_f32(&[channels], 0.1, &mut next_id),
        );
        insert(
            WeightKind::RecurrentDecay,
            mk_f32(&[heads], -0.5, &mut next_id),
        );
        insert(
            WeightKind::RecurrentTimeBias,
            mk_f32(&[heads], 0.1, &mut next_id),
        );
        insert(
            WeightKind::StateSpaceSkip,
            mk_f32(&[heads], 0.2, &mut next_id),
        );
        insert(
            WeightKind::StateSpaceNorm,
            mk_f32(&[inner], 1.0, &mut next_id),
        );
        insert(
            WeightKind::RecurrentOutput,
            mk_f16(&[hidden, inner], 0.05, &mut next_id),
        );

        let output_norm = Some(mk_f16(&[hidden], 1.0, &mut next_id));
        let output = OutputWeights::Packed(mk_f16(&[vocab, hidden], 0.05, &mut next_id));
        let stream_views = TargetWeights::build_stream_views(&sublayers, &decoder);
        // Verify zero-copy `[G, U, P]` reshape of `StateSpaceNorm`.
        let norm_view = stream_views
            .get(&WeightRole {
                scope,
                kind: WeightKind::StateSpaceNorm,
            })
            .expect("StateSpaceNorm stream view must be populated");
        assert_eq!(norm_view.extents(), &[2, 2, 16]);

        let weights = TargetWeights {
            embedding,
            embedding_table: EmbeddingTable::whole(),
            entry_norm: None,
            blocks: vec![BlockWeightIndex {
                block: 0,
                roles: sublayers.keys().copied().collect(),
            }],
            sublayers,
            output_norm,
            output,
            stream_views,
            total_weight_bytes: 0,
        };

        // Verify region specs and scratch allocation + active-row slicing for StateSpace.
        let region_specs = build_target_region_specs(
            &decoder,
            &plan,
            bind::RegionWeights::Bound(&weights, &[None], None),
            &layout,
            &PrecisionContract::Exact,
            false,
            unfused_graph.nodes().len(),
            None,
        )
        .expect("StateSpace region specs must build");
        assert_eq!(region_specs.entry_specs.len(), unfused_graph.nodes().len());

        let mut scratch = StepScratchBuffers::allocate_with_elided(
            &charges,
            &decoder,
            &plan,
            RowClass::Verify {
                rows: 4,
                segments: 1,
            },
            &ElidedScratchSet::default(),
            false,
        )
        .expect("StateSpace scratch buffers must allocate");
        let ss_key = (heads, head_width, groups, state_dim);
        {
            let ss_buf = scratch
                .state_space
                .get(&ss_key)
                .expect("StateSpace scratch entry must exist");
            assert_eq!(ss_buf.proj.extents(), &[4, proj_width]);
            assert_eq!(ss_buf.mixed_3d.extents(), &[4, heads, head_width]);
            assert_eq!(ss_buf.gated_3d.extents(), &[4, heads, head_width]);
            assert_eq!(ss_buf.gated_1_3d.extents(), &[4, 1, inner]);
        }
        scratch
            .set_active_rows(2)
            .expect("StateSpace scratch must slice active rows");
        {
            let ss_buf = scratch.state_space.get(&ss_key).unwrap();
            assert_eq!(ss_buf.proj.extents(), &[2, proj_width]);
            assert_eq!(ss_buf.mixed_3d.extents(), &[2, heads, head_width]);
            assert_eq!(ss_buf.gated_3d.extents(), &[2, heads, head_width]);
            assert_eq!(ss_buf.gated_1_3d.extents(), &[2, 1, inner]);
        }

        // Verify `state_space_gate`, `attention_project`, and `attention_output`
        // compile cleanly via `TargetCatalog`, and exercise full 2-step execution
        // whenever upstream `state_space` codegen compiles.
        let mut probe_cat = TargetCatalog::new(device.clone()).expect("new catalog");
        probe_cat
            .prepare::<magnitude_kernels::entries::attention_project::Entry>(
                &bind::state_space_project_spec(&binding, true, false, PrecisionContract::Exact),
            )
            .expect("state_space attention_project must prepare");
        probe_cat
            .prepare::<magnitude_kernels::entries::state_space_gate::Entry>(
                &bind::state_space_gate_spec(&binding, PrecisionContract::Exact),
            )
            .expect("state_space_gate must prepare");
        probe_cat
            .prepare::<magnitude_kernels::entries::attention_output::Entry>(
                &bind::state_space_output_spec(&binding, false, PrecisionContract::Exact),
            )
            .expect("state_space attention_output must prepare");

        let catalog = TargetCatalog::with_precision(device.clone(), PrecisionContract::Exact)
        .expect("StateSpace catalog preparation must succeed");

        let mut program =
            DecoderProgram::from_weights(catalog, weights, decoder, plan, None, DeviceId(0))
                .expect("construct StateSpace DecoderProgram");

        // Allocate 3 slab-backed recurrent arenas (bank_count = 3, tape_rows = 1).
        let banks = 3usize;
        let tape_rows = 1u64;
        let win_reg = [seismic::SlabRegion {
            element: f16,
            row_shape: vec![conv_width - 1 + tape_rows, channels],
        }];
        let state_reg = [seismic::SlabRegion {
            element: Element::f32(),
            row_shape: vec![heads, head_width, state_dim],
        }];
        let tape_reg = [seismic::SlabRegion {
            element: Element::f32(),
            row_shape: vec![tape_rows, tape_width],
        }];
        let max_granule = 256 * 1024u64;
        let pool_charges = seismic::PoolCharges::one(&charges);
        let slab_pool = seismic::Pool::open(
            &pool_charges,
            seismic::Contract::DeviceOnly,
            max_granule,
            4 * max_granule,
        )
        .expect("open state_space slab pool");
        let win_slabs = seismic::SlabTensor::in_pool(
            &charges,
            &slab_pool,
            banks as u64,
            banks as u64,
            &win_reg,
        )
        .expect("alloc window slab");
        win_slabs
            .add_slab(seismic::SlabFill::Zeroed)
            .expect("back window slab 0");
        let win_t = win_slabs.logical_region(0).expect("window logical region");

        let state_slabs = seismic::SlabTensor::in_pool(
            &charges,
            &slab_pool,
            banks as u64,
            banks as u64,
            &state_reg,
        )
        .expect("alloc state slab");
        state_slabs
            .add_slab(seismic::SlabFill::Zeroed)
            .expect("back state slab 0");
        let state_t = state_slabs.logical_region(0).expect("state logical region");

        let tape_slabs = seismic::SlabTensor::in_pool(
            &charges,
            &slab_pool,
            banks as u64,
            banks as u64,
            &tape_reg,
        )
        .expect("alloc tape slab");
        tape_slabs
            .add_slab(seismic::SlabFill::Zeroed)
            .expect("back tape slab 0");
        let tape_t = tape_slabs.logical_region(0).expect("tape logical region");

        let mk_arena = |comp: usize, t: &Tensor, bank_bytes: u64| {
            RecurrentArenaBinding {
                component_index: comp,
                spec: ComponentSpec {
                    dtype: t.element().dtype().unwrap(),
                    shape: t.extents()[1..].iter().map(|&d| d as usize).collect(),
                },
                bank_component_bytes: bank_bytes,
                bank_count: banks,
                binding: BufferBinding::from_tensor(
                    t,
                    state::RECURRENT_ARENA_ALLOC_ID_BASE + comp as u64,
                ),
            }
        };
        let state_bindings = StateBindings {
            kv_planes: Vec::new(),
            recurrent_arenas: vec![
                mk_arena(0, &win_t, win_t.byte_len() / banks as u64),
                mk_arena(1, &state_t, state_t.byte_len() / banks as u64),
                mk_arena(2, &tape_t, tape_t.byte_len() / banks as u64),
            ],
            recurrent_slab_banks: banks as u32,
            kv_cache_bytes: 0,
            recurrent_state_bytes: win_t.byte_len() + state_t.byte_len() + tape_t.byte_len(),
        };

        let row_class = RowClass::Decode { segments: 1 };
        let demand = Demand::LOGITS | Demand::SELECT;
        let run_step = |program: &mut DecoderProgram, tok: i32, src_bank: i32, dst_bank: i32| {
            let meta = StepLaunchMetadata {
                plan_key: StepPlanKey::new(row_class, demand),
                row_class,
                actual_rows: 1,
                actual_slots: 1,
                tokens: TokenInput::Host(vec![tok]),
                positions: vec![[src_bank, 0, 0, 0]],
                row_slots: vec![0],
                slot_segments: vec![[0, 1]],
                history_domains: Vec::new(),
                recurrent_banks: vec![RecurrentBankStep {
                    slot_index: 0,
                    bank: src_bank,
                    previous_tape: 0,
                    following_bank: dst_bank,
                    stop: 1,
                }],
                readout: ReadoutSelection {
                    demand,
                    out_rows: vec![0],
                    feature_rows: Vec::new(),
                    select_rows: vec![0],
                    draws: vec![[0, 0, 0, 0, 0, 0]],
                    shaping: Vec::new(),
                    history: Vec::new(),
                    mask_rows: Vec::new(),
                    masks: Vec::new(),
                    mask_words: 0,
                    mask_count: 0,
                },
            };
            program
                .execute_step(&meta, &state_bindings)
                .expect("StateSpace CPU step must succeed")
        };

        let r1 = run_step(&mut program, 2, 0, 1);
        let readout1 = r1.readout.expect("step 1 readout");
        let logits1_bytes = readout1
            .logits
            .expect("step 1 logits")
            .tensor()
            .read_to_host()
            .expect("read step 1 logits");
        let logits1: Vec<f32> = logits1_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(logits1.len(), vocab as usize);
        assert!(logits1.iter().all(|v| v.is_finite()));
        assert!(logits1.iter().any(|&v| v.abs() > 1e-6));

        // Verify bank 1 recurrent state became non-zero after step 1.
        let state_bytes = state_slabs
            .slab_region(0, 0)
            .expect("state slab region")
            .expect("backed state slab 0")
            .read_to_host()
            .expect("read state arena");
        let bank_f32s = (heads * head_width * state_dim) as usize;
        let bank1_vals: Vec<f32> = state_bytes[bank_f32s * 4..bank_f32s * 8]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!(
            bank1_vals.iter().any(|&v| v.abs() > 1e-6),
            "StateSpace step 1 must populate bank 1 recurrent state"
        );

        // Step 2 reads bank 1 and writes bank 2.
        let r2 = run_step(&mut program, 5, 1, 2);
        let readout2 = r2.readout.expect("step 2 readout");
        let logits2_bytes = readout2
            .logits
            .expect("step 2 logits")
            .tensor()
            .read_to_host()
            .expect("read step 2 logits");
        let logits2: Vec<f32> = logits2_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!(logits2.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn speculative_device_selected_guesses_verify_and_fail_closed() {
        use crate::{
            EmbeddingBinding, ReadoutBinding, ReadoutHead, TargetProgramPlan,
        };
        use magnitude_family_contracts::ResidualForm;
        use seismic::{BackendName, Charges, DType, Devices, Element, Tensor};

        let hidden = 64u64;
        let vocab = 32u64;
        let f16 = Element::f16();

        let mut decoder = minimal_decoder(0, ResidualForm::Single);
        decoder.hidden = hidden;
        decoder.vocabulary = vocab;
        let plan = TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            Vec::new(),
            ReadoutBinding {
                norm: f16,
                head: ReadoutHead::Packed {
                    weight: f16,
                    weight_scale: 0,
                },
                activation: f16,
            },
            None,
            None,
            DType::F16,
        );

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU device");
        let charges = Charges::tally(&device);
        let catalog =
            TargetCatalog::with_precision(device.clone(), PrecisionContract::Exact)
                .expect("prepare catalog");

        let f32_to_f16_bits = |val: f32| -> u16 {
            let bits = val.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let mant = bits & 0x007F_FFFF;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7C00
            } else {
                sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
            }
        };

        let mut next_id = state::WEIGHT_ALLOC_ID_BASE;
        let mut emb_bytes = Vec::with_capacity((vocab * hidden) as usize * 2);
        for tok in 0..vocab {
            for dim in 0..hidden {
                let sign = if (tok + dim) % 3 == 0 { -1.0f32 } else { 1.0f32 };
                let val = sign * (0.05 + 0.02 * (((tok * 5 + dim) % 11) as f32));
                emb_bytes.extend_from_slice(&f32_to_f16_bits(val).to_le_bytes());
            }
        }
        let emb_t = Tensor::from_host(&charges, f16, &[vocab, hidden], &emb_bytes)
            .expect("alloc embedding");
        let norm_bytes: Vec<u8> = (0..hidden)
            .flat_map(|_| f32_to_f16_bits(1.0).to_le_bytes())
            .collect();
        let norm_t = Tensor::from_host(&charges, f16, &[hidden], &norm_bytes).expect("alloc norm");
        let head_bytes: Vec<u8> = (0..(vocab * hidden))
            .flat_map(|i| {
                f32_to_f16_bits(0.02 + 0.001 * ((i % vocab) as f32)).to_le_bytes()
            })
            .collect();
        let head_t =
            Tensor::from_host(&charges, f16, &[vocab, hidden], &head_bytes).expect("alloc head");

        let weights = TargetWeights {
            embedding: WeightBinding::from_tensors(&emb_t, None, None, &mut next_id),
            embedding_table: EmbeddingTable::whole(),
            entry_norm: None,
            blocks: Vec::new(),
            sublayers: HashMap::new(),
            output_norm: Some(WeightBinding::from_tensors(
                &norm_t,
                None,
                None,
                &mut next_id,
            )),
            output: OutputWeights::Packed(WeightBinding::from_tensors(
                &head_t,
                None,
                None,
                &mut next_id,
            )),
            stream_views: HashMap::new(),
            total_weight_bytes: 0,
        };

        let mut program =
            DecoderProgram::from_weights(catalog, weights, decoder, plan, None, DeviceId(0))
                .expect("construct DecoderProgram");
        let empty_state = StateBindings {
            kv_planes: Vec::new(),
            recurrent_arenas: Vec::new(),
            recurrent_slab_banks: 1,
            kv_cache_bytes: 0,
            recurrent_state_bytes: 0,
        };

        let row_class = RowClass::Verify {
            rows: 4,
            segments: 1,
        };
        let demand = Demand::LOGITS | Demand::SELECT;

        // 1. Valid speculative verification step (`guesses: Some(_)`, `[4, 2] i32`).
        let selected_pairs: [[i32; 2]; 4] = [[1, 0], [3, 0], [5, 0], [7, 0]];
        let guess_pairs: [[i32; 2]; 4] = [[3, 1], [5, 1], [7, 2], [0, 0]];
        let pack_pairs = |pairs: &[[i32; 2]]| -> Vec<u8> {
            let mut b = Vec::with_capacity(pairs.len() * 8);
            for &[a, c] in pairs {
                b.extend_from_slice(&a.to_le_bytes());
                b.extend_from_slice(&c.to_le_bytes());
            }
            b
        };
        let selection_bytes = selected_pairs.iter().flat_map(|p| p[0].to_le_bytes()).collect::<Vec<_>>();
        let tokens = Tensor::from_host(&charges, Element::i32(), &[4], &selection_bytes)
            .expect("selected tokens");
        let status = Tensor::zeros(&charges, Element::u32(), &[4]).expect("selection status");
        let packed = Tensor::zeros(&charges, Element::i32(), &[4, 2]).expect("selection view");
        let selected = GraphOutputTensor::with_device_selection(packed, tokens, status, std::rc::Rc::new(()));
        let guess_t = Tensor::from_host(&charges, Element::i32(), &[4, 2], &pack_pairs(&guess_pairs))
            .expect("guesses tensor");
        let guesses = GraphOutputTensor::standalone(guess_t);

        let verify_meta = StepLaunchMetadata {
            plan_key: StepPlanKey::new(row_class, demand),
            row_class,
            actual_rows: 4,
            actual_slots: 1,
            tokens: TokenInput::DeviceSelected {
                selected: selected.clone(),
                guesses: Some(guesses),
            },
            positions: vec![[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]],
            row_slots: vec![0, 0, 0, 0],
            slot_segments: vec![[0, 4]],
            history_domains: Vec::new(),
            recurrent_banks: Vec::new(),
            readout: ReadoutSelection {
                demand,
                out_rows: vec![0, 1, 2, 3],
                feature_rows: Vec::new(),
                select_rows: vec![0, 1, 2, 3],
                draws: vec![[0, 0, 0, 0, 0, 0]; 4],
                shaping: Vec::new(),
                history: Vec::new(),
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        };
        let res = program
            .execute_step(&verify_meta, &empty_state)
            .expect("speculative verify step with guesses: Some(_) must succeed");
        let readout = res.readout.expect("verify readout");
        let logits_bytes = readout
            .logits
            .expect("verify logits")
            .tensor()
            .read_to_host()
            .expect("read verify logits");
        let logits: Vec<f32> = logits_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(logits.len(), 4 * vocab as usize);
        assert!(logits.iter().all(|v| v.is_finite()));

        // `token_rows` must be exported for front-head chaining and match `selected`.
        let token_rows = readout
            .token_rows
            .expect("Demand::SELECT must export token_rows");
        assert_eq!(token_rows.extents(), &[4, 2]);
        assert_eq!(
            token_rows.device_selection_tokens().expect("retain selection column")
                .read_to_host().expect("read token rows"),
            selection_bytes
        );

        // 2. Host-token selecting step must also export `token_rows`.
        let host_meta = StepLaunchMetadata {
            tokens: TokenInput::Host(vec![2, 4, -1, 6]),
            ..verify_meta
        };
        let host_res = program
            .execute_step(&host_meta, &empty_state)
            .expect("host verify step must succeed");
        let host_token_rows = host_res
            .readout
            .expect("host readout")
            .token_rows
            .expect("host Demand::SELECT must export token_rows");
        assert_eq!(host_token_rows.extents(), &[4]);
        assert_eq!(host_token_rows.element(), Element::i32());
        assert_eq!(
            host_token_rows
                .tensor()
                .read_to_host()
                .expect("read host token_rows"),
            [2, 4, -1, 6].into_iter().flat_map(i32::to_le_bytes).collect::<Vec<_>>()
        );

        // 3. Malformed `guesses` shape must fail closed.
        let bad_guess_t = Tensor::zeros(&charges, Element::i32(), &[2, 2]).expect("bad guesses");
        let bad_meta = StepLaunchMetadata {
            tokens: TokenInput::DeviceSelected {
                selected,
                guesses: Some(GraphOutputTensor::standalone(bad_guess_t)),
            },
            ..host_meta
        };
        let err = program
            .submit_step(&bad_meta, &empty_state)
            .err()
            .expect("malformed guesses shape must fail closed");
        assert!(
            err.to_string().contains("invalid speculative guesses"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn pipelined_double_buffered_ab_scratch_decode_parity() {
        use crate::{
            EmbeddingBinding, ReadoutBinding, ReadoutHead, TargetProgramPlan,
        };
        use magnitude_family_contracts::ResidualForm;
        use seismic::{BackendName, Charges, DType, Devices, Element, Tensor};

        let hidden = 64u64;
        let vocab = 32u64;
        let f16 = Element::f16();

        let mut decoder = minimal_decoder(0, ResidualForm::Single);
        decoder.hidden = hidden;
        decoder.vocabulary = vocab;
        let plan = TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            Vec::new(),
            ReadoutBinding {
                norm: f16,
                head: ReadoutHead::Packed {
                    weight: f16,
                    weight_scale: 0,
                },
                activation: f16,
            },
            None,
            None,
            DType::F16,
        );

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU device");
        let charges = Charges::tally(&device);
        let catalog =
            TargetCatalog::with_precision(device.clone(), PrecisionContract::Exact)
                .expect("prepare catalog");

        let f32_to_f16_bits = |val: f32| -> u16 {
            let bits = val.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let mant = bits & 0x007F_FFFF;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7C00
            } else {
                sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
            }
        };

        let mut next_id = state::WEIGHT_ALLOC_ID_BASE;
        let mut emb_bytes = Vec::with_capacity((vocab * hidden) as usize * 2);
        for tok in 0..vocab {
            for dim in 0..hidden {
                let sign = if (tok + dim) % 3 == 0 { -1.0f32 } else { 1.0f32 };
                let val = sign * (0.05 + 0.02 * (((tok * 5 + dim) % 11) as f32));
                emb_bytes.extend_from_slice(&f32_to_f16_bits(val).to_le_bytes());
            }
        }
        let emb_t = Tensor::from_host(&charges, f16, &[vocab, hidden], &emb_bytes)
            .expect("alloc embedding");
        let norm_bytes: Vec<u8> = (0..hidden)
            .flat_map(|_| f32_to_f16_bits(1.0).to_le_bytes())
            .collect();
        let norm_t = Tensor::from_host(&charges, f16, &[hidden], &norm_bytes).expect("alloc norm");
        let head_bytes: Vec<u8> = (0..(vocab * hidden))
            .flat_map(|i| {
                f32_to_f16_bits(0.02 + 0.001 * ((i % vocab) as f32)).to_le_bytes()
            })
            .collect();
        let head_t =
            Tensor::from_host(&charges, f16, &[vocab, hidden], &head_bytes).expect("alloc head");

        let weights = TargetWeights {
            embedding: WeightBinding::from_tensors(&emb_t, None, None, &mut next_id),
            embedding_table: EmbeddingTable::whole(),
            entry_norm: None,
            blocks: Vec::new(),
            sublayers: HashMap::new(),
            output_norm: Some(WeightBinding::from_tensors(
                &norm_t,
                None,
                None,
                &mut next_id,
            )),
            output: OutputWeights::Packed(WeightBinding::from_tensors(
                &head_t,
                None,
                None,
                &mut next_id,
            )),
            stream_views: HashMap::new(),
            total_weight_bytes: 0,
        };

        let mut program =
            DecoderProgram::from_weights(catalog, weights, decoder, plan, None, DeviceId(0))
                .expect("construct DecoderProgram");
        let empty_state = StateBindings {
            kv_planes: Vec::new(),
            recurrent_arenas: Vec::new(),
            recurrent_slab_banks: 1,
            kv_cache_bytes: 0,
            recurrent_state_bytes: 0,
        };

        let row_class = RowClass::Decode { segments: 1 };
        let demand = Demand::LOGITS;
        let make_decode = |tok: i32, pos: i32| StepLaunchMetadata {
            plan_key: StepPlanKey::new(row_class, demand),
            row_class,
            actual_rows: 1,
            actual_slots: 1,
            tokens: TokenInput::Host(vec![tok]),
            positions: vec![[pos, 0, 0, 0]],
            row_slots: vec![0],
            slot_segments: vec![[0, 1]],
            history_domains: Vec::new(),
            recurrent_banks: Vec::new(),
            readout: ReadoutSelection {
                demand,
                out_rows: vec![0],
                feature_rows: Vec::new(),
                select_rows: vec![0],
                draws: vec![[0, 0, 0, 0, 0, 0]],
                shaping: Vec::new(),
                history: Vec::new(),
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        };

        // 1. Synchronous reference runs stay on slot 0 (zero slot-1 allocation, template_builds == 1).
        let ref_a = program
            .execute_step(&make_decode(3, 0), &empty_state)
            .expect("sync ref A");
        let ref_b = program
            .execute_step(&make_decode(7, 1), &empty_state)
            .expect("sync ref B");
        assert_eq!(program.template_build_count(row_class, demand), 1);
        let ref_logits_a = ref_a
            .readout
            .unwrap()
            .logits
            .unwrap()
            .tensor()
            .read_to_host()
            .unwrap();
        let ref_logits_b = ref_b
            .readout
            .unwrap()
            .logits
            .unwrap()
            .tensor()
            .read_to_host()
            .unwrap();
        assert_ne!(ref_logits_a, ref_logits_b);

        // 2. Deterministically simulate slot 0 still in flight on GPU while step N
        //    is submitted (`--lookahead on` overlap): step N must switch to slot 1
        //    without blocking on slot 0 and allocate disjoint A/B scratch buffers!
        let synthetic_in_flight = Arc::new(SharedOutcome::pending());
        {
            let pin = program
                .compiled_plan_for(row_class, demand)
                .expect("compiled decode plan");
            let mut rt = pin.payload().runtime.lock().expect("runtime lock");
            assert!(rt.slots[1].is_none(), "slot 1 must remain unallocated on sync runs");
            rt.slots[0].as_mut().unwrap().last_in_flight = Some(Arc::clone(&synthetic_in_flight));
            rt.last_slot = 0;
        }

        // Submit step on slot 1 while slot 0 is still unretired (MUST NOT deadlock/wait!).
        let mut sub_b = program
            .submit_step(&make_decode(7, 1), &empty_state)
            .expect("pipelined slot-1 submit must succeed while slot 0 is in flight");

        // Verify slot 1 was allocated with completely disjoint scratch buffers.
        {
            let pin = program
                .compiled_plan_for(row_class, demand)
                .expect("compiled decode plan");
            let rt = pin.payload().runtime.lock().expect("runtime lock");
            assert_eq!(rt.last_slot, 1, "pipelined step must have dispatched on slot 1");
            let s0 = rt.slots[0].as_ref().unwrap();
            let s1 = rt.slots[1].as_ref().expect("slot 1 must be allocated on overlap");
            assert!(
                !s0.scratch
                    .tokens_tensor()
                    .shares_allocation(s1.scratch.tokens_tensor()),
                "slot 0 and slot 1 tokens scratch must be disjoint"
            );
            assert!(
                !s0.scratch
                    .coordinates_tensor()
                    .shares_allocation(s1.scratch.coordinates_tensor()),
                "slot 0 and slot 1 coordinates scratch must be disjoint"
            );
        }

        // Retire synthetic slot-0 step, then submit back-to-back A then B and verify
        // exact parity and zero further template builds!
        synthetic_in_flight.publish(Ok(()));
        sub_b.completion.result().expect("slot 1 step completion");
        let pipe_logits_b = sub_b
            .readout
            .unwrap()
            .logits
            .unwrap()
            .tensor()
            .read_to_host()
            .unwrap();
        assert_eq!(pipe_logits_b, ref_logits_b);

        let builds_after_both_slots = program.template_build_count(row_class, demand);
        assert_eq!(builds_after_both_slots, 2);

        // Next pipelined pair (A on slot 0, B on slot 1) reuses both templates with 0 rebuilds.
        let mut sub_a2 = program
            .submit_step(&make_decode(3, 0), &empty_state)
            .expect("second A submit");
        let mut sub_b2 = program
            .submit_step(&make_decode(7, 1), &empty_state)
            .expect("second B submit");
        sub_a2.completion.result().expect("A2 completion");
        sub_b2.completion.result().expect("B2 completion");
        assert_eq!(
            sub_a2.readout.unwrap().logits.unwrap().tensor().read_to_host().unwrap(),
            ref_logits_a
        );
        assert_eq!(
            sub_b2.readout.unwrap().logits.unwrap().tensor().read_to_host().unwrap(),
            ref_logits_b
        );
        assert_eq!(
            program.template_build_count(row_class, demand),
            builds_after_both_slots,
            "steady-state A/B pipelined decode must reuse both slot templates with zero rebuilds"
        );

        // A direct dispatch changes code and view length with M, but both
        // short prompts fit the same 32-row scratch allocation.
        let mut prefill = |rows: usize| {
            let class = LaunchClass::covering(
                rows, 1, demand, ClassLimits { rows: 32, segments: 1, slots: 1 },
            ).unwrap();
            let mut input = make_decode(3, 0);
            input.plan_key = StepPlanKey::from_launch_class(class);
            input.row_class = input.plan_key.row_class;
            input.actual_rows = rows;
            input.tokens = TokenInput::Host(vec![3; rows]);
            input.positions = (0..rows).map(|i| [i as i32, 0, 0, 0]).collect();
            input.row_slots = vec![0; rows];
            input.slot_segments = vec![[0, rows as i32]];
            program.execute_step(&input, &empty_state).expect("short prefill");
            let pin = program.compiled_plan_for(input.row_class, demand).unwrap();
            let runtime = pin.payload().runtime.lock().unwrap();
            let scratch = &runtime.slots[runtime.last_slot].as_ref().unwrap().scratch;
            assert_eq!(scratch.capacity_rows, 32);
            assert_eq!(scratch.rows, rows);
            (pin.generation_id(), scratch.tokens_tensor().clone())
        };
        let (first, tokens) = prefill(20);
        let (second, next) = prefill(31);
        assert_ne!(first, second);
        assert!(tokens.shares_allocation(&next));
    }

    #[test]
    fn single_gpu_decoder_evicts_unused_prefill_row_classes_and_computes_prefill_buckets() {
        use crate::{EmbeddingBinding, ReadoutBinding, ReadoutHead, TargetProgramPlan};
        use magnitude_family_contracts::ResidualForm;
        use seismic::{BackendName, Charges, DType, Devices, Element, PrecisionContract, Tensor};

        let hidden = 4096u64;
        let vocab = 16u64;
        let f16 = Element::f16();
        let mut definition = crate::fixtures::tiny_definition();
        let mut decoder = minimal_decoder(0, ResidualForm::Single);
        decoder.hidden = hidden;
        decoder.vocabulary = vocab;
        decoder.context_limit = 512;
        definition.decoder = decoder.clone();
        let plan = TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            Vec::new(),
            ReadoutBinding {
                norm: f16,
                head: ReadoutHead::Packed {
                    weight: f16,
                    weight_scale: 0,
                },
                activation: f16,
            },
            None,
            None,
            DType::F16,
        );
        assert!(plan.shard().is_none(), "single-GPU plan must have no shard");

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU device");
        let load = crate::ModelLoadPlan::from_vision(Vec::new());
        let lim = crate::domain::fixtures::loaded::limits(512, false, 1, 1);
        let state_plan = crate::ResourcePlanner::state_plan(
            &definition,
            &load,
            crate::PlannedMethod::Plain,
            magnitude_state::KvCodec::Dense,
            lim,
            crate::ResourceCapacity {
                domain_bytes: 64 << 20,
                tensor_operations: crate::TensorOperations::of(false),
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .expect("plan state for single-GPU decoder");
        let charges = Charges::tally(&device);
        let catalog = TargetCatalog::with_precision(device.clone(), PrecisionContract::Exact)
            .expect("prepare catalog");

        let mut next_id = state::WEIGHT_ALLOC_ID_BASE;
        let zeros_f16 = |elems: u64| vec![0u8; (elems * 2) as usize];
        let emb_t = Tensor::from_host(&charges, f16, &[vocab, hidden], &zeros_f16(vocab * hidden))
            .expect("alloc embedding");
        let norm_t = Tensor::from_host(&charges, f16, &[hidden], &zeros_f16(hidden))
            .expect("alloc norm");
        let head_t = Tensor::from_host(&charges, f16, &[vocab, hidden], &zeros_f16(vocab * hidden))
            .expect("alloc head");
        let weights = TargetWeights {
            embedding: WeightBinding::from_tensors(&emb_t, None, None, &mut next_id),
            embedding_table: EmbeddingTable::whole(),
            entry_norm: None,
            blocks: Vec::new(),
            sublayers: HashMap::new(),
            output_norm: Some(WeightBinding::from_tensors(&norm_t, None, None, &mut next_id)),
            output: OutputWeights::Packed(WeightBinding::from_tensors(
                &head_t,
                None,
                None,
                &mut next_id,
            )),
            stream_views: HashMap::new(),
            total_weight_bytes: 0,
        };

        let mut program = DecoderProgram::from_weights(
            catalog,
            weights,
            decoder,
            plan,
            Some(state_plan),
            DeviceId(0),
        )
        .expect("construct DecoderProgram");

        // Verify `prefill_arena_bytes_for` / `prefill_demand_for` against
        // `VERIFY_ROWS` and monotonic scaling across prefill buckets.
        let verify_rows = magnitude_kernels::entries::constants::VERIFY_ROWS;
        assert_eq!(program.prefill_arena_bytes_for(0, Some(512)), 0);
        assert_eq!(program.prefill_arena_bytes_for(1, Some(1)), 0);
        assert_eq!(program.prefill_arena_bytes_for(1, Some(verify_rows)), 0);
        let arena_32 = program.prefill_arena_bytes_for(1, Some(32));
        let arena_64 = program.prefill_arena_bytes_for(1, Some(64));
        let arena_512 = program.prefill_arena_bytes_for(1, Some(512));
        assert!(arena_32 > 0, "32-row prefill must report positive storage delta above VERIFY_ROWS");
        assert!(arena_64 >= arena_32, "64-row delta ({arena_64}) must be >= 32-row ({arena_32})");
        assert!(arena_512 > arena_32, "512-row delta ({arena_512}) must exceed 32-row ({arena_32})");
        assert_eq!(program.prefill_arena_bytes_for(1, None), arena_512);
        assert_eq!(program.prefill_arena_bytes_for(2, Some(32)), arena_512);
        assert_eq!(program.prefill_demand_for(1, Some(512)).device, arena_512);

        // Cold decoder (no prefill row class bound yet): `live_prefill_arena_covers`
        // MUST return `false` for prefill rows so `ExecutorDomain` never phantom-reuses
        // an unbacked arena without ledger admission, while decode/verify rows stay covered
        // even when exact segments/demand are unproved (`arena == 0`).
        assert!(program.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(1), Some(Demand::LOGITS), Some(1)),
        ));
        assert!(program.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(verify_rows), Some(Demand::LOGITS), None),
        ));
        assert!(!program.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(32), Some(Demand::LOGITS), Some(1)),
        ));
        assert!(!program.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(32), None, None),
        ));
        let empty_state = StateBindings {
            kv_planes: Vec::new(),
            recurrent_arenas: Vec::new(),
            recurrent_slab_banks: 1,
            kv_cache_bytes: 0,
            recurrent_state_bytes: 0,
        };
        let demand = Demand::LOGITS;
        let run_shape = |program: &mut DecoderProgram, rows: usize, segments: usize| {
            let row_class = RowClass::from_shape(rows, segments);
            let meta = StepLaunchMetadata {
                plan_key: StepPlanKey::new(row_class, demand),
                row_class,
                actual_rows: rows,
                actual_slots: 1,
                tokens: TokenInput::Host(vec![1; rows]),
                positions: (0..rows as i32).map(|p| [p, 0, 0, 0]).collect(),
                row_slots: vec![0; rows],
                slot_segments: vec![[0, rows as i32]],
                history_domains: Vec::new(),
                recurrent_banks: Vec::new(),
                readout: ReadoutSelection {
                    demand,
                    out_rows: vec![(rows - 1) as i32],
                    feature_rows: Vec::new(),
                    select_rows: vec![0],
                    draws: vec![[0, 0, 0, 0, 0, 0]],
                    shaping: Vec::new(),
                    history: Vec::new(),
                    mask_rows: Vec::new(),
                    masks: Vec::new(),
                    mask_words: 0,
                    mask_count: 0,
                },
            };
            program.execute_step(&meta, &empty_state).expect("execute step");
        };

        // Execute decode (M=1) + 4 distinct prefill row classes (32, 64, 96, 128)
        // at segments=1. Total = 5 row classes > MAX_RETAINED_ROW_CLASSES (4):
        // single-GPU LRU must evict the oldest prefill class (32) while keeping
        // decode (1) resident.
        for rows in [1usize, 32, 64, 96, 128] {
            run_shape(&mut program, rows, 1);
            assert!(
                program.retained_row_classes() <= crate::mesh::MAX_RETAINED_ROW_CLASSES,
                "single-GPU retained row classes ({}) exceeded cap ({}) after rows={rows}",
                program.retained_row_classes(),
                crate::mesh::MAX_RETAINED_ROW_CLASSES,
            );
        }
        assert!(program.has_row_count(1), "decode row class must stay pinned");
        assert!(
            !program.has_row_count(32),
            "oldest prefill row class (32) must be evicted on single-GPU LRU overflow"
        );
        assert!(program.has_row_count(128), "most recent prefill class must remain cached");
        // Live coverage tracks exact bound `(row_class (rows, segments), demand, ...)`:
        // - evicted 32 -> false (no phantom reuse after LRU eviction)
        // - live 128 with matching `(Demand::LOGITS, segments=1)` -> true
        // - live 128 with mismatched `Demand::NONE` -> false (no phantom reuse across demands)
        // - same-demand segment-change negative control: `(128, Demand::LOGITS, segments=2)` -> false
        // - unknown segments negative control: `(128, Demand::LOGITS, segments=None)` -> false
        // - overlay / multi-place negative controls -> false
        assert!(!program.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(32), Some(Demand::LOGITS), Some(1)),
        ));
        assert!(program.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(128), Some(Demand::LOGITS), Some(1)),
        ));
        assert!(!program.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(128), Some(Demand::NONE), Some(1)),
        ));
        assert!(
            !program.live_prefill_arena_covers(
                1,
                PrefillCoverageQuery::plain(Some(128), Some(Demand::LOGITS), Some(2)),
            ),
            "same-demand segment change (1 -> 2) must refuse phantom reuse"
        );
        assert!(
            !program.live_prefill_arena_covers(
                1,
                PrefillCoverageQuery::plain(Some(128), Some(Demand::LOGITS), None),
            ),
            "unknown segments (None) must be treated as unproved (false)"
        );
        assert!(
            !program.live_prefill_arena_covers(
                1,
                PrefillCoverageQuery::Exact(LivePrefillShape {
                    overlays: 1,
                    ..LivePrefillShape::plain(
                        128,
                        Demand::LOGITS,
                        std::num::NonZeroUsize::new(1).unwrap(),
                    )
                }),
            ),
            "overlay mismatch must refuse phantom reuse"
        );
        assert!(
            !program.live_prefill_arena_covers(
                2,
                PrefillCoverageQuery::plain(Some(128), Some(Demand::LOGITS), Some(1)),
            ),
            "multi-place query must not claim live coverage from single-chunk backing"
        );

        // Switching M=128 from segments=1 -> segments=2 evicts segments=1 and
        // binds segments=2: coverage must flip cleanly while `segments: None` stays false.
        run_shape(&mut program, 128, 2);
        assert!(!program.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(128), Some(Demand::LOGITS), Some(1)),
        ));
        assert!(program.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(128), Some(Demand::LOGITS), Some(2)),
        ));
        assert!(!program.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(128), Some(Demand::LOGITS), None),
        ));

        // Detach all prefill row classes (`rows > VERIFY_MAX_ROWS`) as `release_group` does.
        let retired = program
            .detach_rows(|rows| rows > bind::VERIFY_MAX_ROWS)
            .expect("prefill row classes must detach into a retirement closure");
        assert!(program.has_row_count(1), "decode row class must survive prefill eviction");
        for rows in [32u64, 64, 96, 128] {
            assert!(!program.has_row_count(rows), "prefill class {rows} must be detached");
            for segs in [1usize, 2] {
                assert!(
                    !program.live_prefill_arena_covers(
                        1,
                        PrefillCoverageQuery::plain(Some(rows), Some(Demand::LOGITS), Some(segs)),
                    ),
                    "detached prefill class ({rows}, segments={segs}) must report live_prefill_arena_covers == false"
                );
            }
        }
        retired();
        assert!(
            program.detach_rows(|rows| rows > bind::VERIFY_MAX_ROWS).is_none(),
            "second detach with no prefill classes must return None"
        );
    }

    #[test]
    fn row_class_lru_enforces_cap_after_same_row_replacement_and_new_row_class() {
        use crate::{EmbeddingBinding, ReadoutBinding, ReadoutHead, TargetProgramPlan};
        use magnitude_family_contracts::ResidualForm;
        use seismic::{BackendName, Charges, DType, Devices, Element, PrecisionContract, Tensor};

        let hidden = 64u64;
        let vocab = 16u64;
        let f16 = Element::f16();
        let mut decoder = minimal_decoder(0, ResidualForm::Single);
        decoder.hidden = hidden;
        decoder.vocabulary = vocab;
        decoder.context_limit = 512;
        let plan = TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            Vec::new(),
            ReadoutBinding {
                norm: f16,
                head: ReadoutHead::Packed {
                    weight: f16,
                    weight_scale: 0,
                },
                activation: f16,
            },
            None,
            None,
            DType::F16,
        );

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU device");
        let charges = Charges::tally(&device);
        let catalog = TargetCatalog::with_precision(device.clone(), PrecisionContract::Exact)
            .expect("prepare catalog");

        let mut next_id = state::WEIGHT_ALLOC_ID_BASE;
        let zeros_f16 = |elems: u64| vec![0u8; (elems * 2) as usize];
        let emb_t = Tensor::from_host(&charges, f16, &[vocab, hidden], &zeros_f16(vocab * hidden))
            .expect("alloc embedding");
        let norm_t = Tensor::from_host(&charges, f16, &[hidden], &zeros_f16(hidden))
            .expect("alloc norm");
        let head_t = Tensor::from_host(&charges, f16, &[vocab, hidden], &zeros_f16(vocab * hidden))
            .expect("alloc head");
        let weights = TargetWeights {
            embedding: WeightBinding::from_tensors(&emb_t, None, None, &mut next_id),
            embedding_table: EmbeddingTable::whole(),
            entry_norm: None,
            blocks: Vec::new(),
            sublayers: HashMap::new(),
            output_norm: Some(WeightBinding::from_tensors(&norm_t, None, None, &mut next_id)),
            output: OutputWeights::Packed(WeightBinding::from_tensors(
                &head_t,
                None,
                None,
                &mut next_id,
            )),
            stream_views: HashMap::new(),
            total_weight_bytes: 0,
        };

        let mut program =
            DecoderProgram::from_weights(catalog, weights, decoder, plan, None, DeviceId(0))
                .expect("construct DecoderProgram");
        let empty_state = StateBindings {
            kv_planes: Vec::new(),
            recurrent_arenas: Vec::new(),
            recurrent_slab_banks: 1,
            kv_cache_bytes: 0,
            recurrent_state_bytes: 0,
        };
        let demand = Demand::LOGITS;
        let run_shape = |program: &mut DecoderProgram, rows: usize, segments: usize| {
            let row_class = RowClass::from_shape(rows, segments);
            let meta = StepLaunchMetadata {
                plan_key: StepPlanKey::new(row_class, demand),
                row_class,
                actual_rows: rows,
                actual_slots: 1,
                tokens: TokenInput::Host(vec![1; rows]),
                positions: (0..rows as i32).map(|p| [p, 0, 0, 0]).collect(),
                row_slots: vec![0; rows],
                slot_segments: vec![[0, rows as i32]],
                history_domains: Vec::new(),
                recurrent_banks: Vec::new(),
                readout: ReadoutSelection {
                    demand,
                    out_rows: vec![(rows - 1) as i32],
                    feature_rows: Vec::new(),
                    select_rows: vec![0],
                    draws: vec![[0, 0, 0, 0, 0, 0]],
                    shaping: Vec::new(),
                    history: Vec::new(),
                    mask_rows: Vec::new(),
                    masks: Vec::new(),
                    mask_words: 0,
                    mask_count: 0,
                },
            };
            program.execute_step(&meta, &empty_state).expect("execute step");
        };
        let assert_lru_matches_registered = |program: &DecoderProgram| {
            let registered: std::collections::BTreeSet<RowClass> = program
                .registered_families
                .keys()
                .map(|k| k.step_key.row_class)
                .collect();
            let tracked: std::collections::BTreeSet<RowClass> =
                program.rank_row_lru.iter().copied().collect();
            assert_eq!(tracked.len(), program.rank_row_lru.len(), "no duplicate LRU entries");
            assert_eq!(
                tracked, registered,
                "rank_row_lru must exactly equal registered distinct row classes"
            );
            assert!(
                registered.len() <= crate::mesh::MAX_RETAINED_ROW_CLASSES,
                "distinct registered row classes ({}) exceeded MAX_RETAINED_ROW_CLASSES ({})",
                registered.len(),
                crate::mesh::MAX_RETAINED_ROW_CLASSES
            );
        };

        // 1. Fill exactly MAX_RETAINED_ROW_CLASSES (4) distinct row classes: [1, 32, 64, 96].
        for rows in [1usize, 32, 64, 96] {
            run_shape(&mut program, rows, 1);
            assert_lru_matches_registered(&program);
        }
        assert_eq!(program.retained_row_classes(), crate::mesh::MAX_RETAINED_ROW_CLASSES);

        // 2. Replace row class 64 via same-row eviction + re-registration (as on
        //    collective-opening mismatch), and also replace segment geometry (1 -> 2).
        program.evict_rows(|rows| rows == 64);
        assert_lru_matches_registered(&program);
        run_shape(&mut program, 64, 1);
        assert_lru_matches_registered(&program);
        assert_eq!(program.retained_row_classes(), crate::mesh::MAX_RETAINED_ROW_CLASSES);
        run_shape(&mut program, 64, 2);
        assert_lru_matches_registered(&program);
        assert_eq!(program.retained_row_classes(), crate::mesh::MAX_RETAINED_ROW_CLASSES);

        // 3. Add a 5th distinct row count (128): must evict oldest prefill (32),
        //    never allowing 5 distinct row classes to survive!
        run_shape(&mut program, 128, 1);
        assert_lru_matches_registered(&program);
        assert_eq!(program.retained_row_classes(), crate::mesh::MAX_RETAINED_ROW_CLASSES);
        assert!(program.has_row_count(1), "decode must stay pinned");
        assert!(!program.has_row_count(32), "oldest prefill class (32) must be evicted");
        assert!(program.has_row_count(64), "replaced class (64) must remain tracked and alive");
        assert!(program.has_row_count(96));
        assert!(program.has_row_count(128));
    }

    #[test]
    fn try_recycle_scratch_rolls_back_slot_on_resize_and_install_failures() {
        use crate::{EmbeddingBinding, ReadoutBinding, ReadoutHead, TargetProgramPlan};
        use magnitude_family_contracts::ResidualForm;
        use seismic::{BackendName, Charges, DType, Devices, Element, PrecisionContract, Tensor};

        let hidden = 64u64;
        let vocab = 16u64;
        let f16 = Element::f16();
        let mut decoder = minimal_decoder(0, ResidualForm::Single);
        decoder.hidden = hidden;
        decoder.vocabulary = vocab;
        decoder.context_limit = 128;
        let plan = TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            Vec::new(),
            ReadoutBinding {
                norm: f16,
                head: ReadoutHead::Packed {
                    weight: f16,
                    weight_scale: 0,
                },
                activation: f16,
            },
            None,
            None,
            DType::F16,
        );

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU device");
        let charges = Charges::tally(&device);
        let catalog = TargetCatalog::with_precision(device.clone(), PrecisionContract::Exact)
            .expect("prepare catalog");

        let mut next_id = state::WEIGHT_ALLOC_ID_BASE;
        let zeros_f16 = |elems: u64| vec![0u8; (elems * 2) as usize];
        let emb_t = Tensor::from_host(&charges, f16, &[vocab, hidden], &zeros_f16(vocab * hidden))
            .expect("alloc embedding");
        let norm_t = Tensor::from_host(&charges, f16, &[hidden], &zeros_f16(hidden))
            .expect("alloc norm");
        let head_t = Tensor::from_host(&charges, f16, &[vocab, hidden], &zeros_f16(vocab * hidden))
            .expect("alloc head");
        let weights = TargetWeights {
            embedding: WeightBinding::from_tensors(&emb_t, None, None, &mut next_id),
            embedding_table: EmbeddingTable::whole(),
            entry_norm: None,
            blocks: Vec::new(),
            sublayers: HashMap::new(),
            output_norm: Some(WeightBinding::from_tensors(&norm_t, None, None, &mut next_id)),
            output: OutputWeights::Packed(WeightBinding::from_tensors(
                &head_t,
                None,
                None,
                &mut next_id,
            )),
            stream_views: HashMap::new(),
            total_weight_bytes: 0,
        };

        let mut program =
            DecoderProgram::from_weights(catalog, weights, decoder, plan, None, DeviceId(0))
                .expect("construct DecoderProgram");
        let empty_state = StateBindings {
            kv_planes: Vec::new(),
            recurrent_arenas: Vec::new(),
            recurrent_slab_banks: 1,
            kv_cache_bytes: 0,
            recurrent_state_bytes: 0,
        };
        let demand = Demand::LOGITS;
        let make_prefill_meta = |actual_rows: usize| {
            let row_class = RowClass::from_shape(32, 1);
            StepLaunchMetadata {
                plan_key: StepPlanKey::new(row_class, demand),
                row_class,
                actual_rows,
                actual_slots: 1,
                tokens: TokenInput::Host(vec![1; actual_rows]),
                positions: (0..actual_rows as i32).map(|p| [p, 0, 0, 0]).collect(),
                row_slots: vec![0; actual_rows],
                slot_segments: vec![[0, actual_rows as i32]],
                history_domains: Vec::new(),
                recurrent_banks: Vec::new(),
                readout: ReadoutSelection {
                    demand,
                    out_rows: vec![(actual_rows - 1) as i32],
                    feature_rows: Vec::new(),
                    select_rows: vec![0],
                    draws: vec![[0, 0, 0, 0, 0, 0]],
                    shaping: Vec::new(),
                    history: Vec::new(),
                    mask_rows: Vec::new(),
                    masks: Vec::new(),
                    mask_words: 0,
                    mask_count: 0,
                },
            }
        };

        // Bind a 32-row bucket at actual_rows=20 so `old_family` owns one live idle slot.
        let meta_20 = make_prefill_meta(20);
        program.execute_step(&meta_20, &empty_state).expect("execute 20-row prefill");
        let old_family = program
            .registered_families
            .values()
            .next()
            .expect("registered 32-row family")
            .clone();
        let (
            embedded_before,
            hidden_a_before,
            hidden_b_before,
            tokens_before,
            coords_before,
            id_rows_before,
            elided_before,
            builds_before,
        ) = {
            let pin = program.generation_registry.pin_current(&old_family).unwrap();
            let runtime = pin.payload().runtime.lock().unwrap();
            let slot = runtime.slots[0].as_ref().expect("slot 0 live");
            assert_eq!(slot.scratch.rows, 20);
            assert_eq!(slot.scratch.capacity_rows, 32);
            assert_eq!(
                slot.template.as_ref().map(|t| t.dispatch_rows()),
                Some(20),
                "initial slot must hold a 20-row compiled template"
            );
            (
                slot.scratch.embedded.clone(),
                slot.scratch.hidden_a.clone(),
                slot.scratch.hidden_b.clone(),
                slot.scratch.tokens_tensor().clone(),
                slot.scratch.coordinates_tensor().clone(),
                slot.scratch.identity_rows.clone(),
                pin.payload().elided_scratch.clone(),
                runtime.template_builds,
            )
        };
        let expected_id_bytes_20: Vec<u8> =
            (0u32..20).flat_map(|v| v.to_le_bytes()).collect();
        let assert_slot_consistent_at_20 = |program: &DecoderProgram, stage: &str| {
            let pin = program.generation_registry.pin_current(&old_family).unwrap();
            let runtime = pin.payload().runtime.lock().unwrap();
            let slot = runtime.slots[0]
                .as_ref()
                .unwrap_or_else(|| panic!("{stage}: slot 0 must remain present"));
            assert_eq!(slot.scratch.rows, 20, "{stage}: scratch.rows must stay 20");
            assert_eq!(slot.scratch.embedded.extents()[0], 20, "{stage}: embedded view must stay 20");
            assert_eq!(slot.scratch.hidden_a.extents()[0], 20, "{stage}: hidden_a view must stay 20");
            assert_eq!(slot.scratch.hidden_b.extents()[0], 20, "{stage}: hidden_b view must stay 20");
            assert_eq!(slot.scratch.hidden_a_3d.extents()[0], 20, "{stage}: hidden_a_3d view must stay 20");
            assert_eq!(slot.scratch.hidden_b_3d.extents()[0], 20, "{stage}: hidden_b_3d view must stay 20");
            assert_eq!(slot.scratch.tail_proj_f32.extents()[0], 20, "{stage}: tail_proj_f32 view must stay 20");
            assert_eq!(slot.scratch.tail_proj_3d.extents()[0], 20, "{stage}: tail_proj_3d view must stay 20");
            assert_eq!(slot.scratch.tokens_tensor().extents()[0], 20, "{stage}: tokens view must stay 20");
            assert_eq!(slot.scratch.coordinates_tensor().extents()[0], 20, "{stage}: coordinates view must stay 20");
            assert_eq!(slot.scratch.identity_rows.extents()[0], 20, "{stage}: identity_rows view must stay 20");
            assert!(slot.scratch.embedded.shares_allocation(&embedded_before), "{stage}: embedded backing");
            assert!(slot.scratch.hidden_a.shares_allocation(&hidden_a_before), "{stage}: hidden_a backing");
            assert!(slot.scratch.hidden_b.shares_allocation(&hidden_b_before), "{stage}: hidden_b backing");
            assert!(slot.scratch.tokens_tensor().shares_allocation(&tokens_before), "{stage}: tokens backing");
            assert!(slot.scratch.coordinates_tensor().shares_allocation(&coords_before), "{stage}: coordinates backing");
            assert!(slot.scratch.identity_rows.shares_allocation(&id_rows_before), "{stage}: identity_rows backing");
            assert_eq!(
                slot.scratch.identity_rows.read_to_host().expect("read identity_rows"),
                expected_id_bytes_20,
                "{stage}: identity_rows buffer contents must stay 0..20"
            );
            assert_eq!(
                slot.template.as_ref().map(|t| t.dispatch_rows()),
                Some(20),
                "{stage}: 20-row template must remain intact and bound to 20-row views"
            );
        };

        // 1. Bounds failure inside `try_recycle_scratch` (`set_active_rows` > capacity_rows)
        //    must restore `old_family`'s slot untouched with its prior active rows, views, and template.
        let oversized_key = CompiledPlanKey::unmasked(
            &program.plan,
            StepPlanKey::new(RowClass::from_shape(64, 1), demand),
            &program.precision,
        );
        assert!(
            program
                .try_recycle_scratch(&oversized_key, Some(&old_family), &elided_before)
                .is_err(),
            "oversized set_active_rows must fail"
        );
        assert_slot_consistent_at_20(&program, "oversize bounds failure");

        // 2. Late mid-slice failure AFTER earlier views (`embedded`, `hidden_a`,
        //    `hidden_b`, `tokens`, ...) have already sliced to 32: inject a 1-row
        //    backing on the late `coordinates` field so `slice_leading` fails mid-way
        //    both directly via `set_active_rows_with_hooks` and end-to-end through
        //    `try_recycle_scratch`. Every view, host shadow, `rows`, and `template`
        //    must remain untouched at 20 (never pairing the 20-row template with
        //    partially 32-row views!).
        let short_coords = coords_before.slice_leading(0, 1).expect("1-row coords slice");
        let orig_backing_coords = {
            let pin = program.generation_registry.pin_current(&old_family).unwrap();
            let mut runtime = pin.payload().runtime.lock().unwrap();
            let slot = runtime.slots[0].as_mut().expect("slot 0 live");
            let orig = slot.scratch.swap_backing_coordinates_for_test(short_coords);
            let mut shadow_calls = 0usize;
            let err = slot.scratch.set_active_rows_with_hooks(
                28,
                |_, _, _| Ok(()),
                |_, _| shadow_calls += 1,
            );
            assert!(err.is_err(), "late coordinates slice must fail after earlier slices succeed");
            assert_eq!(
                shadow_calls, 0,
                "mid-slice failure must never overwrite identity_rows host shadow"
            );
            orig
        };
        assert_slot_consistent_at_20(&program, "mid-slice set_active_rows_with_hooks failure");

        let mid_slice_key = CompiledPlanKey::unmasked(
            &program.plan,
            StepPlanKey::new(RowClass::from_shape(28, 1), demand),
            &program.precision,
        );
        assert!(
            program
                .try_recycle_scratch(&mid_slice_key, Some(&old_family), &elided_before)
                .is_err(),
            "try_recycle_scratch must propagate late mid-slice failure"
        );
        assert_slot_consistent_at_20(&program, "mid-slice try_recycle_scratch rollback");
        // Restore the valid 32-row coordinates capacity backing before testing certification.
        {
            let pin = program.generation_registry.pin_current(&old_family).unwrap();
            let mut runtime = pin.payload().runtime.lock().unwrap();
            let slot = runtime.slots[0].as_mut().expect("slot 0 live");
            let _ = slot.scratch.swap_backing_coordinates_for_test(orig_backing_coords);
        }

        // 3. Late failure AT certification AFTER every view slice (including
        //    `identity_rows`) succeeds: certification receives the staged 28-row
        //    `identity_rows` view, fails, never calls `record_host_tensor_shadow`,
        //    and leaves every view, shadow, `rows`, and `template` intact at 20.
        {
            let pin = program.generation_registry.pin_current(&old_family).unwrap();
            let mut runtime = pin.payload().runtime.lock().unwrap();
            let slot = runtime.slots[0].as_mut().expect("slot 0 live");
            let mut cert_saw_rows = None;
            let mut shadow_calls = 0usize;
            let err = slot.scratch.set_active_rows_with_hooks(
                28,
                |staged_id, vals, bound| {
                    cert_saw_rows = Some((staged_id.extents()[0], vals.len(), bound));
                    Err("injected certification failure".into())
                },
                |_, _| shadow_calls += 1,
            );
            assert!(err.is_err(), "injected certification failure must abort set_active_rows");
            assert_eq!(
                cert_saw_rows,
                Some((28, 28, 28)),
                "certifier must inspect the staged 28-row identity_rows view"
            );
            assert_eq!(
                shadow_calls, 0,
                "failed certification must abort BEFORE recording host tensor shadow"
            );
        }
        assert_slot_consistent_at_20(&program, "late certification failure");

        // 4. Failure during `ensure_compiled_plan`'s `register_family` after
        //    recycling `old_family`'s slot (and committing 32-row views) must roll
        //    the exact backing slot back to 20 across every view, shadow, and template.
        let meta_31 = make_prefill_meta(31);
        let input_31 = StepUploadView::from_metadata(&meta_31);
        let selection_31 = input_31
            .admit_selection_with_masks(&program.geometry, &program.plan, &meta_31.readout.masks)
            .expect("admit 31-row selection");
        let key_31 = program
            .admitted_plan_key(
                &input_31,
                selection_31,
                StepSource::Direct,
                Some(StepStateSource::Direct(&empty_state)),
                &program.precision,
            )
            .expect("observe 31-row workload");
        let colliding_family = program.family_id_for_key(&key_31);
        assert_ne!(colliding_family, old_family);

        // Pre-occupy `colliding_family` in `generation_registry` with an independent
        // decode payload so `old_family`'s payload stays uniquely owned (allowing
        // `try_recycle_scratch` to actually borrow slot 0) while `register_family` fails.
        let decode_meta = {
            let row_class = RowClass::Decode { segments: 1 };
            StepLaunchMetadata {
                plan_key: StepPlanKey::new(row_class, demand),
                row_class,
                actual_rows: 1,
                actual_slots: 1,
                tokens: TokenInput::Host(vec![1]),
                positions: vec![[0, 0, 0, 0]],
                row_slots: vec![0],
                slot_segments: vec![[0, 1]],
                history_domains: Vec::new(),
                recurrent_banks: Vec::new(),
                readout: ReadoutSelection {
                    demand,
                    out_rows: vec![0],
                    feature_rows: Vec::new(),
                    select_rows: vec![0],
                    draws: vec![[0, 0, 0, 0, 0, 0]],
                    shaping: Vec::new(),
                    history: Vec::new(),
                    mask_rows: Vec::new(),
                    masks: Vec::new(),
                    mask_words: 0,
                    mask_count: 0,
                },
            }
        };
        let decode_input = StepUploadView::from_metadata(&decode_meta);
        let decode_selection = decode_input
            .admit_selection_with_masks(&program.geometry, &program.plan, &decode_meta.readout.masks)
            .expect("admit decode selection");
        let decode_key = program
            .admitted_plan_key(
                &decode_input,
                decode_selection,
                StepSource::Direct,
                Some(StepStateSource::Direct(&empty_state)),
                &program.precision,
            )
            .expect("observe decode workload");
        let mut dummy_cache = FormedRegionCompileCache::new();
        let dummy_plan = Arc::new(
            program
                .form_row_plan(&decode_key, &HashMap::new(), None, &mut dummy_cache)
                .expect("form independent dummy plan"),
        );
        let dummy_compat = program.binding_compatibility_key_for_plan(&decode_key, &dummy_plan);
        let dummy_digest = GraphCompatDigest(dummy_plan.code_digest);
        program
            .generation_registry
            .register_family(colliding_family.clone(), dummy_compat, dummy_digest, dummy_plan, None)
            .expect("pre-register colliding family");

        assert!(
            program.ensure_compiled_plan(&key_31, None).is_err(),
            "colliding register_family must fail"
        );
        assert_slot_consistent_at_20(&program, "register_family collision rollback");
        // Clean up the synthetic collision and confirm the rolled-back family still
        // executes with its preserved template (zero rebuilds) and valid shadow/cert.
        assert!(program.generation_registry.remove_family(&colliding_family));
        program
            .execute_step(&meta_20, &empty_state)
            .expect("rolled-back 20-row family must still execute cleanly");
        {
            let pin = program.generation_registry.pin_current(&old_family).unwrap();
            let runtime = pin.payload().runtime.lock().unwrap();
            assert_eq!(
                runtime.template_builds, builds_before,
                "rolled-back slot must reuse its preserved 20-row template with zero rebuilds"
            );
        }
    }

    #[test]
    fn step_scratch_set_active_rows_is_transactional_on_mid_slice_and_cert_failures() {
        use crate::{EmbeddingBinding, ReadoutBinding, ReadoutHead, TargetProgramPlan};
        use magnitude_family_contracts::ResidualForm;
        use seismic::{BackendName, Charges, DType, Devices, Element};

        let hidden = 64u64;
        let vocab = 16u64;
        let f16 = Element::f16();
        let mut decoder = minimal_decoder(0, ResidualForm::Single);
        decoder.hidden = hidden;
        decoder.vocabulary = vocab;
        decoder.context_limit = 128;
        let plan = TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            Vec::new(),
            ReadoutBinding {
                norm: f16,
                head: ReadoutHead::Packed {
                    weight: f16,
                    weight_scale: 0,
                },
                activation: f16,
            },
            None,
            None,
            DType::F16,
        );
        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU device");
        let charges = Charges::tally(&device);
        let mut scratch = StepScratchBuffers::allocate_with_elided(
            &charges,
            &decoder,
            &plan,
            RowClass::from_shape(32, 1),
            &bind::ElidedScratchSet::default(),
            false,
        )
        .expect("allocate 32-row scratch");
        scratch.set_active_rows(20).expect("initial slice 32 -> 20");

        let embedded_20 = scratch.embedded.clone();
        let hidden_a_20 = scratch.hidden_a.clone();
        let hidden_b_20 = scratch.hidden_b.clone();
        let tokens_20 = scratch.tokens_tensor().clone();
        let coords_20 = scratch.coordinates_tensor().clone();
        let id_rows_20 = scratch.identity_rows.clone();
        let expected_id_bytes_20: Vec<u8> =
            (0u32..20).flat_map(|v| v.to_le_bytes()).collect();
        let assert_views_at_20 = |s: &StepScratchBuffers, stage: &str| {
            assert_eq!(s.rows, 20, "{stage}: rows");
            assert_eq!(s.embedded.extents()[0], 20, "{stage}: embedded");
            assert_eq!(s.hidden_a.extents()[0], 20, "{stage}: hidden_a");
            assert_eq!(s.hidden_b.extents()[0], 20, "{stage}: hidden_b");
            assert_eq!(s.hidden_a_3d.extents()[0], 20, "{stage}: hidden_a_3d");
            assert_eq!(s.hidden_b_3d.extents()[0], 20, "{stage}: hidden_b_3d");
            assert_eq!(s.tail_proj_f32.extents()[0], 20, "{stage}: tail_proj_f32");
            assert_eq!(s.tail_proj_3d.extents()[0], 20, "{stage}: tail_proj_3d");
            assert_eq!(s.tokens_tensor().extents()[0], 20, "{stage}: tokens");
            assert_eq!(s.coordinates_tensor().extents()[0], 20, "{stage}: coordinates");
            assert_eq!(s.identity_rows.extents()[0], 20, "{stage}: identity_rows");
            assert!(s.embedded.shares_allocation(&embedded_20), "{stage}: embedded backing");
            assert!(s.hidden_a.shares_allocation(&hidden_a_20), "{stage}: hidden_a backing");
            assert!(s.hidden_b.shares_allocation(&hidden_b_20), "{stage}: hidden_b backing");
            assert!(s.tokens_tensor().shares_allocation(&tokens_20), "{stage}: tokens backing");
            assert!(s.coordinates_tensor().shares_allocation(&coords_20), "{stage}: coords backing");
            assert!(s.identity_rows.shares_allocation(&id_rows_20), "{stage}: identity_rows backing");
            assert_eq!(
                s.identity_rows.read_to_host().expect("read identity_rows"),
                expected_id_bytes_20,
                "{stage}: identity_rows buffer bytes"
            );
        };
        assert_views_at_20(&scratch, "initial 20-row state");

        // 1. Mid-slice failure AFTER `embedded`, `hidden_*`, `tail_proj_*`, `tokens`
        //    all slice to 28: fails on late `coordinates`, leaves every view and shadow at 20.
        let short_coords = coords_20.slice_leading(0, 1).expect("1-row coords slice");
        let orig_coords = scratch.swap_backing_coordinates_for_test(short_coords);
        let mut shadow_calls = 0usize;
        assert!(
            scratch
                .set_active_rows_with_hooks(28, |_, _, _| Ok(()), |_, _| shadow_calls += 1)
                .is_err(),
            "late coordinates slice must fail"
        );
        assert_eq!(shadow_calls, 0, "mid-slice failure must not record host shadow");
        assert_views_at_20(&scratch, "after mid-slice failure");
        let _ = scratch.swap_backing_coordinates_for_test(orig_coords);

        // 2. Certification failure AFTER every view slice (including `identity_rows`)
        //    succeeds: certifier sees staged 28-row view, fails before shadow/commit.
        let mut cert_seen = None;
        shadow_calls = 0;
        assert!(
            scratch
                .set_active_rows_with_hooks(
                    28,
                    |staged_id, vals, bound| {
                        cert_seen = Some((staged_id.extents()[0], vals.len(), bound));
                        Err("injected cert failure".into())
                    },
                    |_, _| shadow_calls += 1,
                )
                .is_err(),
            "certification failure must abort commit"
        );
        assert_eq!(cert_seen, Some((28, 28, 28)));
        assert_eq!(shadow_calls, 0, "failed certification must not record host shadow");
        assert_views_at_20(&scratch, "after certification failure");

        // 3. Successful resize 20 -> 32 -> 20 commits cleanly across all views & shadow.
        scratch.set_active_rows(32).expect("resize 20 -> 32");
        assert_eq!(scratch.rows, 32);
        assert_eq!(scratch.embedded.extents()[0], 32);
        assert_eq!(scratch.identity_rows.extents()[0], 32);
        scratch.set_active_rows(20).expect("restore 32 -> 20");
        assert_views_at_20(&scratch, "after 20 -> 32 -> 20 roundtrip");
    }
}

#[cfg(test)]
mod stored_read_tests {
    use super::QueuedStoredReads;
    use crate::planning::DirectoryForm;
    use crate::stored_table::{StepRows, test_table};
    use std::sync::Arc;

    #[test]
    fn rank_ngram_reads_abandon_refusals_and_abort_unfenced_submissions() {
        let (path, table) = test_table("rank-ngram", 4, DirectoryForm::Hashed);
        let table = Arc::new(table);
        let queue = |ids| {
            let step = table.queue(StepRows::Known(vec![ids])).unwrap();
            let read = step.read.clone();
            let value = step.value;
            let guard = QueuedStoredReads {
                reads: vec![(Arc::clone(&table), step)],
            };
            (guard, read, value)
        };

        // Before submission, dropping the guard must free all four rows.
        let (guard, read, value) = queue(vec![1, 2, 3, 4]);
        drop(guard);
        assert!(read.reached(value).unwrap());

        for (ids, invalid) in [
            (vec![5, 6, 7, 8], false),
            (vec![1 << 20], true),
            (vec![1, 2], false),
        ] {
            let (guard, read, value) = queue(ids);
            assert_eq!(guard.check_gates(true).is_err(), invalid);
            assert!(table.failure(value).is_none(), "rank consumes its own failure");
            if invalid {
                drop(guard);
            } else {
                let (_reads, mut releases) = guard.into_submitted();
                assert!(!read.reached(value).unwrap());
                releases.retire(true).unwrap();
            }
            assert!(read.reached(value).unwrap());
        }

        // After issue, an uncertain completion cannot return rows to circulation.
        let (guard, _, _) = queue(vec![1, 2]);
        guard.check_gates(true).unwrap();
        let (reads, mut releases) = guard.into_submitted();
        releases.retire(false).unwrap();
        assert!(table.queue(StepRows::Known(vec![vec![3]])).is_err());
        drop(reads);
        drop(table);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn ragged_recurrent_step_observes_and_maps_scan_visits_distinct_from_kv_history() {
        use std::collections::BTreeMap;

        use super::bind::{DomainTablePack, HistoryDomainsView, RecurrentUploadView, RowDispatchMode, StepUploadView, TokenInputView};
        use super::{
            build_target_step_graph_with_specs, CompiledPlanKey, MixerStageNodes, RowClass,
            SelectionMode, StepPlanKey, TargetStepSource, IDENTITY_SHAPING,
        };
        use crate::planning::fixtures::{fixture_definition, fixture_manifest, LIMITS};
        use crate::{
            MixerProgramSlot, ShortConvBinding, ShortConvShape, StateSpaceBinding,
            StateSpaceScales, StateSpaceShape, SublayerTail, TargetBlockProgramSlot,
            TargetProgramPlan,
        };
        use magnitude_batching::{Demand, HISTORY_WIDTH};
        use magnitude_family_contracts::{
            Block, InputNorm, Operator, OutputForm, RmsNorm, ShortConv, StateSpace, Sublayer,
            WeightDescriptor,
        };
        use seismic::measure::pricing::{ObservedHistory, RecurrentScanVisits};
        use seismic::{DType, DeviceId, Element};

        let weight = |name: &str, shape: &[u64]| WeightDescriptor {
            name: name.into(),
            shape: shape.to_vec(),
            transforms: Vec::new(),
        };

        // Pure host hybrid 3-block decoder: block 0 = Attention (KV history),
        // block 1 = StateSpace (3-scan replay/prefix/suffix recurrent scan),
        // block 2 = ShortConv (primary-segment short_conv_rows). Zero `Devices::discover`.
        let mut definition = fixture_definition();
        let hidden = definition.decoder.hidden;
        let load = crate::ModelLoadPlan::derive(
            &fixture_manifest(&definition),
            &definition,
            crate::ComponentSelection { head: false, vision: false },
            seismic::Layout::Rows16,
            crate::PlannedMethod::Plain,
            LIMITS,
        )
        .unwrap();
        let base_programs = load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        let base_plan = base_programs.target();
        let attn_block_slot = base_plan.blocks()[0].clone();

        let heads = 4u64;
        let head_width = 16u64;
        let state_dim = 32u64;
        let groups = 2u64;
        let conv_width = 4u64;
        let norm_group = 32u64;
        let ssm_shape = StateSpaceShape {
            hidden,
            heads,
            head_width,
            state: state_dim,
            groups,
            convolution_width: conv_width,
            norm_heads: norm_group / head_width,
        };
        let proj_width = ssm_shape.projection_width();
        let channels = ssm_shape.channels();
        let inner = ssm_shape.inner();

        definition.decoder.blocks.push(Block {
            transition: None,
            sublayers: vec![Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: weight("b1.ssm_in_norm", &[hidden]),
                    epsilon: 1e-5,
                }),
                op: Operator::StateSpace(Box::new(StateSpace {
                    heads,
                    head_width,
                    state: state_dim,
                    groups,
                    convolution_width: conv_width,
                    norm_group,
                    projection: weight("b1.ssm_proj", &[proj_width, hidden]),
                    convolution: weight("b1.ssm_conv", &[channels, conv_width]),
                    convolution_bias: weight("b1.ssm_conv_bias", &[channels]),
                    decay: weight("b1.ssm_decay", &[heads]),
                    time_bias: weight("b1.ssm_time_bias", &[heads]),
                    skip: weight("b1.ssm_skip", &[heads]),
                    norm: RmsNorm {
                        weight: weight("b1.ssm_norm", &[inner]),
                        epsilon: 1e-5,
                    },
                    output: weight("b1.ssm_out", &[hidden, inner]),
                })),
                post_conv: None,
                output: OutputForm::Residual,
            }],
        });
        definition.decoder.blocks.push(Block {
            transition: None,
            sublayers: vec![Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: weight("b2.sc_in_norm", &[hidden]),
                    epsilon: 1e-5,
                }),
                op: Operator::ShortConv(Box::new(ShortConv {
                    channels: hidden,
                    width: conv_width,
                    input_gate: weight("b2.sc_b", &[hidden, hidden]),
                    value: weight("b2.sc_x", &[hidden, hidden]),
                    output_gate: weight("b2.sc_c", &[hidden, hidden]),
                    convolution: weight("b2.sc_conv", &[hidden, conv_width]),
                    output: weight("b2.sc_out", &[hidden, hidden]),
                })),
                post_conv: None,
                output: OutputForm::Residual,
            }],
        });

        let f16 = Element::f16();
        let ssm_binding = StateSpaceBinding {
            shape: ssm_shape,
            norm: f16,
            projection: f16,
            output: f16,
            activation: f16,
            scales: StateSpaceScales::default(),
        };
        let sc_binding = ShortConvBinding {
            shape: ShortConvShape {
                hidden,
                channels: hidden,
                convolution_width: conv_width,
            },
            norm: f16,
            input_gate: f16,
            output_gate: f16,
            value: f16,
            output: f16,
            activation: f16,
            tail: SublayerTail::Residual,
        };
        let hybrid_plan = TargetProgramPlan::new(
            base_plan.embedding(),
            vec![
                attn_block_slot,
                TargetBlockProgramSlot::new(MixerProgramSlot::StateSpace(ssm_binding), None),
                TargetBlockProgramSlot::new(MixerProgramSlot::ShortConv(sc_binding), None),
            ],
            base_plan.readout(),
            None,
            None,
            DType::F16,
        );

        let class = RowClass::Prefill { rows: 80, segments: 1 };
        let demand = Demand::SELECT;
        let selection_mode = SelectionMode::default_for(&hybrid_plan, class, demand);
        let (graph, _scratch, layout) = build_target_step_graph_with_specs(
            DeviceId(0),
            &definition.decoder,
            &hybrid_plan,
            None,
            class,
            demand,
            selection_mode,
            0,
            &[],
            false,
        )
        .expect("hybrid attention + recurrent + short_conv step graph must build purely on host");

        let tokens = [0i32; 80];
        let positions = [[0i32; 4]; 80];
        let out_rows = [79i32];
        let select_rows = [0i32];
        let draws = [[0u32; 6]];
        let shaping = [IDENTITY_SHAPING];
        let history_buf = [[0i32; HISTORY_WIDTH]];
        let banks = [0i32, 1, 2];
        let prev_tape = [0i32, 0, 0];
        let next_banks = [3i32, 4, 5];
        let stop = [64i32, 0, 16];

        let mut kv_pack = DomainTablePack::with_capacity(0, 80);
        for row in 0..80i32 {
            kv_pack.push_row(row, &[[0, 64]], [0, 1]);
        }
        let kv_packs = [kv_pack];

        let observe_with_tape = |segments: &[[i32; 2]],
                                 actual_slots: usize,
                                 tape_slice: &[i32],
                                 stop_slice: &[i32]|
         -> Result<super::TargetWorkload, String> {
            let input = StepUploadView {
                plan_key: StepPlanKey::new(class, demand),
                row_class: class,
                actual_rows: 80,
                tokens: TokenInputView::Host(&tokens),
                positions: &positions,
                history_domains: HistoryDomainsView::Packed(&kv_packs),
                recurrent: RecurrentUploadView::Batch {
                    actual_slots,
                    segments,
                    bank: &banks[..actual_slots],
                    previous_tape: tape_slice,
                    following_bank: &next_banks[..actual_slots],
                    stop: stop_slice,
                },
                out_rows: &out_rows,
                feature_rows: &[],
                select_rows: &select_rows,
                draws: &draws,
                shaping: &shaping,
                history: &history_buf,
                mask_rows: &[],
                mask_words: 0,
                mask_count: 0,
            };
            let selection = input.admit_selection(&definition.decoder, &hybrid_plan)?;
            super::TargetWorkload::observe(
                &input,
                selection,
                super::StepSource::Direct,
                &hybrid_plan,
                None,
                None,
                RowDispatchMode::Direct,
            )
        };
        let observe = |segments: &[[i32; 2]], actual_slots: usize| {
            observe_with_tape(
                segments,
                actual_slots,
                &prev_tape[..actual_slots],
                &stop[..actual_slots],
            )
        };

        // 1. Ragged skewed profile with ordered zero-length middle segment: [64, 0, 16].
        let w_skewed = observe(&[[0, 64], [64, 64], [64, 80]], 3).unwrap();
        // 2. Reordered profile with same multiset of lengths: [16, 0, 64].
        let w_reordered = observe(&[[0, 16], [16, 16], [16, 80]], 3).unwrap();
        // 3. Balanced 2-segment profile with same 80 total steps: [40, 40].
        let w_balanced = observe(&[[0, 40], [40, 80]], 2).unwrap();
        // 4. Same segments as `w_skewed`, but non-empty replay tape and partial stop (suffix).
        let w_taped =
            observe_with_tape(&[[0, 64], [64, 64], [64, 80]], 3, &[2, 0, 1], &[48, 0, 10]).unwrap();

        assert_ne!(w_skewed, w_reordered, "segment order must distinguish TargetWorkload");
        assert!(
            w_skewed.same_binding(&w_reordered),
            "same recurrent slot count & guards must keep binding compatibility"
        );
        assert_ne!(w_skewed, w_balanced);
        assert_ne!(
            w_skewed, w_taped,
            "replay tape and prefix/suffix split must distinguish TargetWorkload"
        );
        assert!(w_skewed.same_binding(&w_taped));

        // Fail closed on inverted / negative segment ranges or truncated segment tables.
        assert!(observe(&[[0, 10], [10, 5], [10, 20]], 3).is_err());
        assert!(observe(&[[-1, 10], [10, 20], [20, 30]], 3).is_err());
        assert!(observe(&[[0, 64], [64, 80]], 3).is_err());
        assert!(observe_with_tape(&[[0, 64], [64, 64], [64, 80]], 3, &[-1, 0, 0], &stop).is_err());
        assert!(observe_with_tape(&[[0, 64], [64, 64], [64, 80]], 3, &prev_tape, &[64, -1, 16]).is_err());

        // Map onto step-graph node positions and verify strict separation from KV ObservedHistory.
        let mut key = CompiledPlanKey::unmasked(
            &hybrid_plan,
            StepPlanKey::new(class, demand),
            &crate::ResolvedNumericalProfile::standard().contract(),
        );
        let kv_observed = ObservedHistory::from(65u32);
        let mut w_with_kv = w_skewed.clone();
        w_with_kv.history = super::HistoryInput::Observed(BTreeMap::from([(0, kv_observed.clone())]));
        key.workload = Some(w_with_kv);

        let kv_map = TargetStepSource::valuation(&key, &layout, &graph).unwrap();
        let scan_map = TargetStepSource::scan_valuation(&key, &layout, &graph).unwrap();

        assert_eq!(kv_map.len(), 1);
        assert_eq!(scan_map.len(), 2, "both StateSpace and ShortConv blocks must receive scan_visits");
        let (&kv_node_pos, kv_val) = kv_map.iter().next().unwrap();
        assert_eq!(*kv_val, kv_observed);

        let expected_ssm_id = match layout.blocks[1].mixer {
            MixerStageNodes::StateSpace(n) => n.step,
            other => panic!("expected StateSpace mixer on block 1, got {other:?}"),
        };
        let expected_sc_id = match layout.blocks[2].mixer {
            MixerStageNodes::ShortConv(n) => n.conv,
            other => panic!("expected ShortConv mixer on block 2, got {other:?}"),
        };
        let ssm_node_pos = graph
            .nodes()
            .iter()
            .position(|n| n.id == expected_ssm_id)
            .expect("StateSpace step node in graph");
        let sc_node_pos = graph
            .nodes()
            .iter()
            .position(|n| n.id == expected_sc_id)
            .expect("ShortConv conv node in graph");
        assert_ne!(kv_node_pos, ssm_node_pos);
        assert_ne!(kv_node_pos, sc_node_pos);

        let ssm_val = &scan_map[&ssm_node_pos];
        assert_eq!(
            *ssm_val,
            RecurrentScanVisits::from_split_segments(
                &[[0, 64], [64, 64], [64, 80]],
                &[0, 0, 0],
                &[64, 0, 16],
            )
            .unwrap()
        );
        assert_eq!(ssm_val.as_slice(), &[64, 0, 16]);
        assert_eq!(ssm_val.visits_for_scan(0), &[0, 0, 0]);
        assert_eq!(ssm_val.visits_for_scan(1), &[64, 0, 16]);
        assert_eq!(ssm_val.visits_for_scan(2), &[0, 0, 0]);

        let sc_val = &scan_map[&sc_node_pos];
        assert_eq!(
            *sc_val,
            RecurrentScanVisits::from_segment_ranges(&[[0, 64], [64, 64], [64, 80]]).unwrap()
        );
        assert_eq!(sc_val.as_slice(), &[64, 0, 16]);
        assert_eq!(sc_val.per_scan(), None);

        // Verify non-empty replay + suffix visits flow through scan_valuation verbatim.
        key.workload = Some(w_taped);
        let taped_scan_map = TargetStepSource::scan_valuation(&key, &layout, &graph).unwrap();
        let taped_ssm = &taped_scan_map[&ssm_node_pos];
        assert_eq!(taped_ssm.as_slice(), &[64, 0, 16]);
        assert_eq!(taped_ssm.visits_for_scan(0), &[2, 0, 1]);
        assert_eq!(taped_ssm.visits_for_scan(1), &[48, 0, 10]);
        assert_eq!(taped_ssm.visits_for_scan(2), &[16, 0, 6]);

        // Parameterizing runtime history clears both KV and recurrent scan valuations.
        let mut runtime_w = w_skewed;
        runtime_w.parameterize_history();
        key.workload = Some(runtime_w);
        assert!(TargetStepSource::scan_valuation(&key, &layout, &graph).is_none());
    }

    #[test]
    fn decode_history_reuse_window_guards_feasibility_and_invalidation_invariants() {
        use super::bind::{DomainTablePack, HistoryDomainsView};
        use super::{
            block_history_cap, BlockHistoryWindow, CompiledPlanKey, Demand, FamilyId,
            HistoryReuseWindow, RowClass, StepPlanKey,
        };
        use crate::planning::fixtures::{fixture_definition, fixture_manifest, LIMITS};
        use magnitude_family_contracts::{HistoryRows, Operator, RowProducer, TokenDomain};
        use seismic::measure::pricing::{HistoryTraversal, ObservedHistory, RecurrentScanVisits};
        use std::collections::BTreeMap;

        let mut definition = fixture_definition();
        definition.decoder.context_limit = 8192;
        assert_eq!(block_history_cap(&definition.decoder, 0), 8192);

        // Sliding-window attention block caps its certified window at `W`.
        let mut windowed_decoder = definition.decoder.clone();
        if let Operator::Attention(attn) = &mut windowed_decoder.blocks[0].sublayers[0].op {
            if let HistoryRows::Own(RowProducer::Projected(proj)) = &mut attn.history[0].rows {
                proj.domain = TokenDomain::Window { tokens: 512 };
            }
        }
        assert_eq!(block_history_cap(&windowed_decoder, 0), 512);

        let load = crate::ModelLoadPlan::derive(
            &fixture_manifest(&definition),
            &definition,
            crate::ComponentSelection { head: false, vision: false },
            seismic::Layout::Rows16,
            crate::PlannedMethod::Plain,
            LIMITS,
        )
        .unwrap();
        let programs = load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        let plan = programs.target();
        let precision = crate::ResolvedNumericalProfile::standard().contract();

        let make_key = |class: RowClass,
                        tokens: i32,
                        fresh_len: i32,
                        columns: usize,
                        scan_visits: BTreeMap<usize, RecurrentScanVisits>| {
            let mut table = DomainTablePack::with_capacity(0, class.rows());
            for r in 0..class.rows() as i32 {
                let cached_len = (tokens - fresh_len).max(0);
                table.push_row(cached_len + r, &[[0, cached_len]], [0, fresh_len]);
            }
            let (segments, primary) = HistoryDomainsView::Packed(&[table])
                .geometry(0, class.rows(), columns)
                .unwrap();
            let mut key = CompiledPlanKey::unmasked(
                plan,
                StepPlanKey::new(class, Demand::SELECT),
                &precision,
            );
            key.workload = Some(super::TargetWorkload {
                experts: None,
                state: None,
                dispatch_rows: class.rows(),
                out_rows: 1,
                feature_rows: 0,
                select_rows: 1,
                mask_count: 0,
                has_mask: false,
                overlay_rows: Vec::new(),
                recurrent_slots: 1,
                visible_segments: vec![segments],
                history: super::HistoryInput::Observed(
                    [(0, ObservedHistory { primary, picked: None })].into(),
                ),
                scan_visits: super::ScanVisitsInput::Observed(scan_visits),
            });
            key
        };

        let plain_scan = BTreeMap::from([(
            1,
            RecurrentScanVisits::from_split_segments(&[[0, 1]], &[0], &[1]).unwrap(),
        )]);
        let anchor_key = make_key(RowClass::Decode { segments: 16 }, 1024, 1, 16, plain_scan.clone());
        let anchor_obs = match &anchor_key.workload.as_ref().unwrap().history {
            super::HistoryInput::Observed(map) => &map[&0],
            _ => unreachable!(),
        };
        let mut bound = BlockHistoryWindow::from_observed(anchor_obs).unwrap();
        bound.hi = 1088;
        let window = HistoryReuseWindow {
            anchor_key: anchor_key.clone(),
            family: FamilyId::new("decode_anchor"),
            certified_generation: super::GenerationId(1),
            bounds: BTreeMap::from([(0, bound)]),
            domain_bounds: vec![(0, bound)],
            has_recurrent_scan_block: false,
            expected_recurrent_visits: None,
            has_short_conv_block: false,
            expected_short_conv_visits: None,
            fast_match_eligible: true,
            certified_span: 64,
        };

        // Consecutive Decode tokens T = 1024, 1025, 1026..=1088 hit the certified window.
        for t in [1024, 1025, 1026, 1088] {
            let k = make_key(RowClass::Decode { segments: 16 }, t, 1, 16, plain_scan.clone());
            assert!(window.matches(&k), "T={t} inside [1024, 1088] must hit reuse window");
        }

        // Depth boundary crossings (forward T=1089, backward T=1023) must miss.
        let k_past = make_key(RowClass::Decode { segments: 16 }, 1089, 1, 16, plain_scan.clone());
        assert!(!window.matches(&k_past));
        assert!(window.is_forward_continuation(&k_past));
        let k_before = make_key(RowClass::Decode { segments: 16 }, 1023, 1, 16, plain_scan.clone());
        assert!(!window.matches(&k_before));
        assert!(!window.is_forward_continuation(&k_before));

        // Non-emptiness feasibility boundary (T=0 vs T>=1) must never be crossed.
        let empty_key = make_key(RowClass::Decode { segments: 16 }, 0, 0, 16, plain_scan.clone());
        assert!(!window.matches(&empty_key));
        let mut non_empty_from_zero = window.clone();
        non_empty_from_zero.bounds.get_mut(&0).unwrap().lo = 0;
        assert!(
            !non_empty_from_zero.matches(&make_key(
                RowClass::Decode { segments: 16 },
                1,
                1,
                16,
                plain_scan.clone(),
            )),
            "empty window (lo=0) must never match non-empty T>=1"
        );

        // Regime / row count / segment-width / mask / overlay / precision / tape changes must miss.
        assert!(!window.matches(&make_key(RowClass::Decode { segments: 32 }, 1025, 1, 32, plain_scan.clone())));
        assert!(!window.matches(&make_key(RowClass::Verify { rows: 4, segments: 16 }, 1025, 1, 16, plain_scan.clone())));
        assert!(!window.matches(&make_key(RowClass::Prefill { rows: 32, segments: 16 }, 1025, 1, 16, plain_scan.clone())));

        let mut k_masked = make_key(RowClass::Decode { segments: 16 }, 1025, 1, 16, plain_scan.clone());
        k_masked.has_mask = true;
        assert!(!window.matches(&k_masked));

        let mut k_overlay = make_key(RowClass::Decode { segments: 16 }, 1025, 1, 16, plain_scan.clone());
        k_overlay.overlays = 1;
        assert!(!window.matches(&k_overlay));

        let taped_scan = BTreeMap::from([(
            1,
            RecurrentScanVisits::from_split_segments(&[[0, 1]], &[2], &[0]).unwrap(),
        )]);
        assert!(
            !window.matches(&make_key(RowClass::Decode { segments: 16 }, 1025, 1, 16, taped_scan)),
            "non-empty replay tape / suffix scan_visits change must invalidate reuse"
        );

        let mut k_picked = make_key(RowClass::Decode { segments: 16 }, 1025, 1, 16, plain_scan.clone());
        if let Some(super::HistoryInput::Observed(map)) = k_picked.workload.as_mut().map(|w| &mut w.history) {
            map.get_mut(&0).unwrap().picked = Some(HistoryTraversal::Uniform(8));
        }
        assert!(!window.matches(&k_picked));

        let mut k_runtime = make_key(RowClass::Decode { segments: 16 }, 1025, 1, 16, plain_scan);
        k_runtime.workload.as_mut().unwrap().parameterize_history();
        assert!(!window.matches(&k_runtime));
    }

    #[test]
    fn decode_history_reuse_matches_fresh_decisions_and_skips_redundant_search() {
        use std::sync::atomic::Ordering;

        use super::*;
        use super::bind::{DomainTablePack, HistoryDomainsView};
        use crate::planning::fixtures::{fixture_definition, fixture_manifest, LIMITS};
        use magnitude_family_contracts::{SublayerIndex, WeightKind, WeightRole, WeightScope};
        use seismic::measure::pricing::ObservedHistory;
        use seismic::{BackendName, Charges, Devices, Element, Tensor};

        let mut definition = fixture_definition();
        definition.decoder.context_limit = 16384;
        let load = crate::ModelLoadPlan::derive(
            &fixture_manifest(&definition),
            &definition,
            crate::ComponentSelection { head: false, vision: false },
            seismic::Layout::Rows16,
            crate::PlannedMethod::Plain,
            LIMITS,
        )
        .unwrap();
        let programs = load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        let plan = programs.target().clone();
        let decoder = definition.decoder.clone();

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Metal)
            .or_else(|_| devices.open_backend(BackendName::Cpu))
            .expect("open Metal or CPU device");
        assert!(!device.is_step_experiment());
        let charges = Charges::tally(&device);
        let precision = crate::ResolvedNumericalProfile::standard().contract();
        let catalog = TargetCatalog::with_precision(device.clone(), precision.clone())
            .expect("prepare catalog");

        let elem = Element::bf16();
        let mut next_id = state::WEIGHT_ALLOC_ID_BASE;
        let mut mk = |dims: &[u64]| -> WeightBinding {
            let elems: usize = dims.iter().map(|&d| d as usize).product();
            let bytes = vec![0u8; elems * 2];
            let t = Tensor::from_host(&charges, elem, dims, &bytes).expect("alloc weight");
            WeightBinding::from_tensors(&t, None, None, &mut next_id)
        };

        let hidden = decoder.hidden;
        let vocab = decoder.vocabulary;
        let width = 64u64;
        let features = 128u64;
        let mut sublayers = HashMap::new();
        let attn_scope = WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 0 });
        for (kind, dims) in [
            (WeightKind::InputNorm, vec![hidden]),
            (WeightKind::QueryGate, vec![2 * 2 * width, hidden]),
            (WeightKind::QueryNorm, vec![width]),
            (WeightKind::Key, vec![width, hidden]),
            (WeightKind::Value, vec![width, hidden]),
            (WeightKind::KeyNorm, vec![width]),
            (WeightKind::AttentionOutput, vec![hidden, 2 * width]),
        ] {
            sublayers.insert(WeightRole { scope: attn_scope, kind }, mk(&dims));
        }
        let ffn_scope = WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 1 });
        for (kind, dims) in [
            (WeightKind::InputNorm, vec![hidden]),
            (WeightKind::DenseGate, vec![features, hidden]),
            (WeightKind::DenseUp, vec![features, hidden]),
            (WeightKind::DenseDown, vec![hidden, features]),
        ] {
            sublayers.insert(WeightRole { scope: ffn_scope, kind }, mk(&dims));
        }
        let weights = TargetWeights {
            embedding: mk(&[vocab, hidden]),
            embedding_table: EmbeddingTable::whole(),
            entry_norm: None,
            blocks: Vec::new(),
            sublayers,
            output_norm: Some(mk(&[hidden])),
            output: state::OutputWeights::Packed(mk(&[vocab, hidden])),
            stream_views: HashMap::new(),
            total_weight_bytes: 0,
        };

        let mut program = DecoderProgram::from_weights(
            catalog,
            weights,
            decoder,
            plan.clone(),
            None,
            DeviceId(0),
        )
        .expect("construct attention DecoderProgram");

        let state_shapes = Arc::new(super::bind::workload::StateShapes::dense_attention_block0(
            16384,
            1,
            width,
            width / 4,
        ));
        let make_key = |tokens: i32, columns: usize| {
            let mut table = DomainTablePack::with_capacity(0, 1);
            table.push_row(tokens - 1, &[[0, tokens - 1]], [0, 1]);
            let (segments, primary) = HistoryDomainsView::Packed(&[table])
                .geometry(0, 1, columns)
                .unwrap();
            assert_eq!(primary.at(0, 1), Some(tokens as u32));
            let class = RowClass::Decode { segments: columns };
            let mut key = CompiledPlanKey::unmasked(
                &plan,
                StepPlanKey::new(class, Demand::SELECT),
                &precision,
            );
            key.workload = Some(super::TargetWorkload {
                experts: None,
                state: Some(Arc::clone(&state_shapes)),
                dispatch_rows: 1,
                out_rows: 1,
                feature_rows: 0,
                select_rows: 1,
                mask_count: 0,
                has_mask: false,
                overlay_rows: Vec::new(),
                recurrent_slots: 1,
                visible_segments: vec![segments],
                history: super::HistoryInput::Observed(
                    [(0, ObservedHistory { primary, picked: None })].into(),
                ),
                scan_visits: super::ScanVisitsInput::Observed(BTreeMap::new()),
            });
            key
        };

        let mut fresh_cache = FormedRegionCompileCache::new();
        let mut fresh_digest = |prog: &DecoderProgram, key: &CompiledPlanKey| -> [u8; 32] {
            prog.select_row_plan(key, &HashMap::new(), None, &mut fresh_cache, None)
                .expect("independent fresh selection")
                .fused_plan
                .graph()
                .producer_digest()
        };

        // 1. Initial Decode token T = 1024 compiles and certifies a forward window [1024, 1088].
        let key_1024 = make_key(1024, 16);
        let fam_1024 = program
            .ensure_compiled_plan(&key_1024, None)
            .expect("compile at T = 1024");
        let gen_1024 = program
            .generation_registry
            .active_generation_id(&fam_1024)
            .expect("active generation at 1024");
        let digest_1024 = program
            .generation_registry
            .pin_current(&fam_1024)
            .unwrap()
            .payload()
            .code_digest;
        let searches_after_1024 = program.decode_plan_searches.load(Ordering::Relaxed);
        assert!(searches_after_1024 >= 1);

        // 2. Consecutive Decode tokens T = 1025, 1026 inside the certified window MUST
        //    resolve to the exact same family with ZERO calls to `select_row_plan`.
        let key_1025 = make_key(1025, 16);
        let key_1026 = make_key(1026, 16);
        let fam_1025 = program
            .ensure_compiled_plan(&key_1025, None)
            .expect("reuse at T = 1025");
        let fam_1026 = program
            .ensure_compiled_plan(&key_1026, None)
            .expect("reuse at T = 1026");
        assert_eq!(fam_1025, fam_1024);
        assert_eq!(fam_1026, fam_1024);
        assert_eq!(
            program.decode_plan_searches.load(Ordering::Relaxed),
            searches_after_1024,
            "steady-state decode tokens inside certified window must perform zero plan searches"
        );

        // Verify reused decision inside the stable regime matches independent fresh decisions.
        assert_eq!(digest_1024, fresh_digest(&program, &key_1025));
        assert_eq!(digest_1024, fresh_digest(&program, &key_1026));

        // 3. Crossing past the certified forward window (T = 1089) triggers a fresh search
        //    and agrees with an independent fresh decision at T = 1089.
        let searches_before_1089 = program.decode_plan_searches.load(Ordering::Relaxed);
        let key_1089 = make_key(1089, 16);
        let fam_1089 = program
            .ensure_compiled_plan(&key_1089, None)
            .expect("re-price at window boundary T = 1089");
        assert!(
            program.decode_plan_searches.load(Ordering::Relaxed) > searches_before_1089,
            "crossing certified history window boundary must trigger fresh selection"
        );
        let digest_1089 = program
            .generation_registry
            .pin_current(&fam_1089)
            .unwrap()
            .payload()
            .code_digest;
        assert_eq!(digest_1089, fresh_digest(&program, &key_1089));

        // 4. Jumping backward outside the window (T = 16) triggers fresh search and matches
        //    an independent fresh decision.
        let searches_before_16 = program.decode_plan_searches.load(Ordering::Relaxed);
        let key_16 = make_key(16, 16);
        let fam_16 = program
            .ensure_compiled_plan(&key_16, None)
            .expect("re-price at backward depth T = 16");
        assert!(
            program.decode_plan_searches.load(Ordering::Relaxed) > searches_before_16,
            "backward depth outside certified window must trigger fresh selection"
        );
        let digest_16 = program
            .generation_registry
            .pin_current(&fam_16)
            .unwrap()
            .payload()
            .code_digest;
        assert_eq!(digest_16, fresh_digest(&program, &key_16));

        // 5. Crossing a binding/segment-width regime boundary (segments 16 -> 32) produces
        //    a distinct family and distinct generation matching an independent fresh decision.
        let key_wider = make_key(1026, 32);
        let fam_wider = program
            .ensure_compiled_plan(&key_wider, None)
            .expect("compile on segment width boundary");
        let gen_wider = program
            .generation_registry
            .active_generation_id(&fam_wider)
            .expect("active generation at segments = 32");
        let digest_wider = program
            .generation_registry
            .pin_current(&fam_wider)
            .unwrap()
            .payload()
            .code_digest;
        assert_ne!(fam_wider, fam_1024);
        assert_ne!(gen_wider, gen_1024);
        assert_eq!(digest_wider, fresh_digest(&program, &key_wider));
    }
}
