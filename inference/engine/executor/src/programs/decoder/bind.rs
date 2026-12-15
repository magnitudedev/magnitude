//! Per-step launch metadata packing (`StepLaunchMetadata`), row-class
//! topology classification (`RowClass`, `StepPlanKey`), reusable per-step
//! scratch & upload buffers (`StepScratchBuffers`, `StepOutputBuffers`),
//! and real Wave 1/2 kernel node action binding (`NodeActions`) for
//! [`super::DecoderProgram`].

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use magnitude_batching::{Demand, HistoryTables, LaunchClass, HISTORY_WIDTH, SHAPING_WIDTH};
use magnitude_family_contracts::{
    ActivationDType, Decoder, EmbeddingScale, EntryNorm, ExitNorm, HeadNorm, HistoryReads,
    HyperConnectionMixing, IndexerKeys, InputNorm, Operator, OutputForm, PoolNorm, ResidualForm,
    RoutedInputBasis, Selection, SublayerIndex, WeightKind, WeightRole, WeightScope,
};
use magnitude_kernels::entries;
use magnitude_state::{HistoryValue, LayerRef, VectorKind};
use seismic::kernel::{
    DispatchDimSource, DispatchEncoder, KernelEntry, FormedCompiledKernel, RegionEntrySourceSpec,
    RegionPortWire, RowRegime, ScratchSlotId, StepGraphError, StepNodeAction, StepNodeId,
};
use seismic::{Charges, Element, PrecisionContract, Tensor};
use seismic::step::{
    EntryResourceEstimate, OpBarrierFlags, ParallelDomainSummary, RegionValueId,
};

use crate::experts::transport::{ExpertService, LandingOutcome, SignalWork, StepSnapshotPin};
use crate::native::step::FusedStepPlan;
use crate::operators::streams::BlockStreams;
use crate::operators::compiled::{self as compiled_ops, ReadoutHeadStageNodes};
use crate::planning::{DenseBinding, GateSpec, NGramGateForm, SeparateGate};
use crate::{
    FeedForwardProgramSlot, GraphOutputTensor, MixerProgramSlot, SublayerTail, TargetLaunchCore,
    TargetProgramPlan, TargetTokens,
};

#[cfg(test)]
mod generation;
mod probe;
pub(super) use probe::RouterCapture;
pub(super) mod picked;
pub(crate) use picked::picked_dims;
mod storage;
pub(super) mod workload;
pub(super) use workload::resolve_target_entries;
pub(super) use storage::{block_attention_bytes, routed_slot_bytes};
pub(super) use storage::BlockAttentionScratch;
pub(crate) use storage::target_plan_storage;
pub(super) use storage::{output_abi, readout_rows, AllocationSnapshot};
pub(super) use storage::StorageFailure;
use storage::{LayoutFailure, Metadata};

use super::builder::{
    IDENTITY_SHAPING, ROUTED_TILE_ROWS, AdmittedSelectionPlan, FfnStageNodes,
    MixerStageNodes, SelectionMode, StepGraphLayout, routed_group_max_blocks,
};
use super::state::{
    BlockRecurrentSlots, IndexerPlaneViews, PickedPlanes, SelectionPlanes, KvHistoryBinding, KvPlaneIndex,
    NGramArenaViews, NGramBuffers, RotaryBuffers, StateBackingIdentity, StateBindings,
    TargetWeights, WeightBinding, block_recurrent_slots,
};

/// Maximum padded row count classified as multi-row decode / speculative verify
/// before transitioning to the prefill topology class.
pub const VERIFY_MAX_ROWS: usize = 16;

/// Execution regime and shape class used to select a cached
/// [`seismic::kernel::CompiledStepPlan`] and its [`seismic::kernel::GraphCompatDigest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RowClass {
    /// Single-token autoregressive decode (`M = 1`).
    Decode { segments: usize },
    /// Multi-row decode or speculative verification (`1 < M <= VERIFY_MAX_ROWS`).
    Verify { rows: usize, segments: usize },
    /// Prompt prefill (`M > VERIFY_MAX_ROWS`).
    Prefill { rows: usize, segments: usize },
}

impl RowClass {
    /// Classify a validated [`LaunchClass`] into a row class.
    pub fn from_launch_class(class: LaunchClass) -> Self {
        Self::from_shape(class.rows(), class.segments())
    }

    /// Classify a physical dispatch shape, including exact-size mesh launches.
    pub(crate) fn from_shape(rows: usize, segments: usize) -> Self {
        assert!(rows > 0 && segments > 0, "empty decoder dispatch shape");
        if rows == 1 {
            Self::Decode { segments }
        } else if rows <= VERIFY_MAX_ROWS {
            Self::Verify { rows, segments }
        } else {
            Self::Prefill { rows, segments }
        }
    }

    /// Padded row count (`M`) of this class.
    pub const fn rows(self) -> usize {
        match self {
            Self::Decode { .. } => 1,
            Self::Verify { rows, .. } | Self::Prefill { rows, .. } => rows,
        }
    }

    /// Padded history-segment count of this class.
    pub const fn segments(self) -> usize {
        match self {
            Self::Decode { segments }
            | Self::Verify { segments, .. }
            | Self::Prefill { segments, .. } => segments,
        }
    }

    pub const fn is_decode(self) -> bool {
        matches!(self, Self::Decode { .. })
    }

    pub const fn is_verify(self) -> bool {
        matches!(self, Self::Verify { .. })
    }

    pub const fn is_prefill(self) -> bool {
        matches!(self, Self::Prefill { .. })
    }

    /// Short human-readable label for node names and diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Decode { .. } => "decode",
            Self::Verify { .. } => "verify",
            Self::Prefill { .. } => "prefill",
        }
    }

    /// Corresponding [`RowRegime`] used to select regime-specialized kernels
    /// (`Decode` -> `M=1`, `Verify` -> `M=16`, `Prefill` -> `M=2048`).
    pub const fn regime(self) -> RowRegime {
        match self {
            Self::Decode { .. } => RowRegime::Decode,
            Self::Verify { .. } => RowRegime::Verify,
            Self::Prefill { .. } => RowRegime::Prefill,
        }
    }
}

/// Execution mode controlling active-row slicing for a [`RowClass`] step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RowDispatchMode {
    /// Direct execution (Metal, Vulkan, CPU, or uncaptured CUDA): binds the
    /// exact active row count (`actual_rows`) so partial prefill/verify steps
    /// never waste compute or bandwidth on padded tail rows.
    Direct,
    /// CUDA Graph capture/replay: stays capacity-stable at `row_class.rows()`
    /// so captured graphs never invalidate across varying `actual_rows`.
    CudaGraphCaptured,
}

/// Compute the active row count (`M`) to dispatch for a step.
///
/// Fails closed if `actual_rows == 0` or `actual_rows > row_class.rows()`.
/// For [`RowDispatchMode::Direct`], returns `Ok(actual_rows)` (e.g. `1384`
/// instead of `2048`), eliminating dead-row compute and DRAM traffic on
/// partial prefill/verify steps. For [`RowDispatchMode::CudaGraphCaptured`],
/// stays capacity-stable at `row_class.rows()` so captured graphs never
/// invalidate on varying `actual_rows`.
#[inline]
pub(crate) fn resolve_dispatch_rows(
    row_class: RowClass,
    actual_rows: usize,
    mode: RowDispatchMode,
) -> Result<usize, String> {
    let capacity = row_class.rows();
    if actual_rows == 0 || actual_rows > capacity {
        return Err(format!(
            "invalid actual_rows {actual_rows} for row_class {row_class:?} (capacity {capacity}): must be in 1..={capacity}"
        ));
    }
    match mode {
        RowDispatchMode::Direct => Ok(actual_rows),
        RowDispatchMode::CudaGraphCaptured => Ok(capacity),
    }
}

/// Cache key selecting a compiled [`seismic::kernel::CompiledStepPlan`] (and its
/// [`seismic::kernel::GraphCompatDigest`]) inside [`super::DecoderProgram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StepPlanKey {
    pub row_class: RowClass,
    pub demand_bits: u32,
}

impl StepPlanKey {
    pub fn new(row_class: RowClass, demand: Demand) -> Self {
        Self {
            row_class,
            demand_bits: demand.bits(),
        }
    }

    pub fn from_launch_class(class: LaunchClass) -> Self {
        Self::new(RowClass::from_launch_class(class), class.demand())
    }

    pub fn demand(self) -> Demand {
        Demand::from_bits(self.demand_bits)
            .expect("RowClassKey stored invalid Demand bits")
    }
}

/// Source of input tokens for a target step.
#[derive(Clone)]
pub enum TokenInput {
    /// Host-provided token IDs for each padded row of the launch class.
    Host(Vec<i32>),
    /// Device-selected token rows from a preceding front/speculative step.
    DeviceSelected {
        selected: GraphOutputTensor,
        guesses: Option<GraphOutputTensor>,
    },
}

/// Packed page/block table and context-length metadata for one history domain.
#[derive(Clone, Debug)]
pub struct DomainTablePack {
    pub domain_index: usize,
    /// Per-row KV destination addresses (`[rows]`).
    pub destinations: Vec<i32>,
    /// Flattened visible `[start, end)` page ranges across all rows.
    pub visible_ranges: Vec<[i32; 2]>,
    /// Prefix offsets into `visible_ranges` (`[rows + 1]`).
    pub visible_offsets: Vec<u32>,
    /// Total visible context length per row (`[rows]`).
    pub context_lengths: Vec<u32>,
    /// Per-row fresh causal window `[start, end)` (`[rows]`).
    pub fresh_ranges: Vec<[i32; 2]>,
}

impl DomainTablePack {
    pub(crate) fn with_capacity(domain_index: usize, rows: usize) -> Self {
        let mut visible_offsets = Vec::with_capacity(rows + 1);
        visible_offsets.push(0);
        Self {
            domain_index,
            destinations: Vec::with_capacity(rows),
            visible_ranges: Vec::new(),
            visible_offsets,
            context_lengths: Vec::with_capacity(rows),
            fresh_ranges: Vec::with_capacity(rows),
        }
    }

    pub(crate) fn push_row(&mut self, destination: i32, visible: &[[i32; 2]], fresh: [i32; 2]) {
        let mut length = (fresh[1] - fresh[0]) as u32;
        for &[start, end] in visible {
            length = length.saturating_add((end - start) as u32);
        }
        self.destinations.push(destination);
        self.visible_ranges.extend_from_slice(visible);
        self.visible_offsets.push(
            u32::try_from(self.visible_ranges.len()).expect("history range count exceeds u32"),
        );
        self.context_lengths.push(length);
        self.fresh_ranges.push(fresh);
    }
}

/// Per-slot recurrent bank routing for `ShortConv` / `GatedDelta` / `StateSpace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrentBankStep {
    pub slot_index: usize,
    pub bank: i32,
    pub previous_tape: i32,
    pub following_bank: i32,
    pub stop: i32,
}

/// Packed readout and sampling parameters for one target step.
#[derive(Clone, Debug, Default)]
pub struct ReadoutSelection {
    pub demand: Demand,
    pub out_rows: Vec<i32>,
    /// Optional row indices for `Demand::FEATURES`. When empty, feature
    /// extraction uses `out_rows`. When non-empty, feature extraction and
    /// logit/selection readout are decoupled so all-row features never force
    /// computing and discarding `M * V` logits.
    pub feature_rows: Vec<i32>,
    pub select_rows: Vec<i32>,
    pub draws: Vec<[u32; 6]>,
    pub shaping: Vec<[f32; SHAPING_WIDTH]>,
    pub history: Vec<[i32; HISTORY_WIDTH]>,
    pub mask_rows: Vec<i32>,
    pub masks: Vec<Arc<[u32]>>,
    pub mask_words: usize,
    pub mask_count: usize,
}

/// Complete per-step launch metadata packed from a [`TargetLaunchCore`].
pub struct StepLaunchMetadata {
    pub plan_key: StepPlanKey,
    pub row_class: RowClass,
    pub actual_rows: usize,
    pub actual_slots: usize,
    pub tokens: TokenInput,
    /// Per-row 4-axis coordinates / RoPE positions (`[rows, 4]`).
    pub positions: Vec<[i32; 4]>,
    /// Per-row owning slot index (`[rows]`).
    pub row_slots: Vec<i32>,
    /// Per-slot `[start, end)` row span (`[actual_slots]`).
    pub slot_segments: Vec<[i32; 2]>,
    /// Per-domain KV page/range tables and derived context lengths.
    pub history_domains: Vec<DomainTablePack>,
    /// Per-slot recurrent bank transitions.
    pub recurrent_banks: Vec<RecurrentBankStep>,
    /// Readout row selection and sampling parameters.
    pub readout: ReadoutSelection,
}

/// Zero-copy borrowed token input for [`StepScratchBuffers::upload_step_view`].
pub(crate) enum TokenInputView<'a> {
    Host(&'a [i32]),
    DeviceSelected {
        selected: &'a GraphOutputTensor,
        guesses: Option<&'a GraphOutputTensor>,
    },
}

/// Zero-copy borrowed history domain tables from either a live
/// [`TargetLaunchCore`] batch upload or a packed [`StepLaunchMetadata`].
pub(crate) enum HistoryDomainsView<'a> {
    Batch(&'a [HistoryTables]),
    Packed(&'a [DomainTablePack]),
}

impl<'a> HistoryDomainsView<'a> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Batch(h) => h.len(),
            Self::Packed(h) => h.len(),
        }
    }

    /// Return the exact views consumed by the uploader. Missing trailing
    /// rows in a captured table are empty, never repeats of the last row.
    fn visible(&self, domain: usize, row: usize) -> Result<&[[i32; 2]], String> {
        match self {
            Self::Batch(tables) => Ok(tables[domain].visible.get(row)
                .map(Vec::as_slice).unwrap_or_default()),
            Self::Packed(tables) => {
                let table = &tables[domain];
                let Some(offsets) = table.visible_offsets.get(row..=row + 1) else {
                    return Ok(&[]);
                };
                table.visible_ranges.get(offsets[0] as usize..offsets[1] as usize)
                    .ok_or_else(|| format!("invalid history offsets in domain {domain}, row {row}"))
            }
        }
    }

    fn fresh(&self, domain: usize) -> &[[i32; 2]] {
        match self {
            Self::Batch(tables) => &tables[domain].fresh,
            Self::Packed(tables) => &tables[domain].fresh_ranges,
        }
    }

    /// The uploader and the observed traversal consume the same physical rows.
    fn visit_rows(
        &self, domain: usize, rows: usize, columns: usize,
        mut visit: impl FnMut(usize, &[[i32; 2]], [i32; 2]),
    ) -> Result<usize, String> {
        let mut segments = columns.max(1);
        let fresh = self.fresh(domain);
        for row in 0..rows {
            let visible = self.visible(domain, row)?;
            segments = segments.max(visible.len());
            let new = fresh.get(row).copied().unwrap_or_default();
            visible.iter().chain([&new]).try_fold(0u32, |n, &[start, end]| {
                if start < 0 || end < start { return None; }
                n.checked_add((end - start) as u32)
            }).ok_or_else(|| format!("invalid history in domain {domain}, row {row}"))?;
            visit(row, visible, new);
        }
        Ok(segments)
    }

    /// Carry cache span and fresh traversal independently. A reuse claim
    /// requires common disjoint cached spans and growing fresh prefixes.
    pub(super) fn geometry(
        &self, domain: usize, rows: usize, columns: usize,
    ) -> Result<(usize, seismic::measure::pricing::HistoryTraversal), String> {
        use seismic::measure::pricing::HistoryTraversal;
        let first = self.visible(domain, 0)?;
        let [base, end] = self.fresh(domain).first().copied().unwrap_or_default();
        let mut common_cached = first.windows(2).all(|pair| pair[0][1] <= pair[1][0]);
        let mut growing_fresh = true;
        let mut empty_fresh = true;
        let mut fresh = Vec::with_capacity(rows);
        let segments = self.visit_rows(domain, rows, columns, |row, visible, [s, e]| {
            common_cached &= visible == first;
            growing_fresh &= base == s && i64::from(e) == i64::from(end) + row as i64;
            empty_fresh &= s == e;
            fresh.push((e - s) as u32);
        })?;
        let nested = common_cached && (growing_fresh || empty_fresh);
        let lengths = |visible: &[[i32; 2]]| {
            let mut counts = Vec::with_capacity(segments);
            counts.extend(visible.iter().map(|&[s, e]| (e - s) as u32));
            counts.resize(segments, 0);
            std::sync::Arc::<[u32]>::from(counts)
        };
        let mut cached = Vec::with_capacity(rows);
        for row in 0..rows {
            let visible = self.visible(domain, row)?;
            if row != 0 && visible == first {
                cached.push(std::sync::Arc::clone(&cached[0]));
            } else {
                cached.push(lengths(visible));
            }
        }
        Ok((segments, HistoryTraversal::Segmented {
            cached: cached.into(),
            fresh: fresh.into(),
            nested,
        }))
    }

}

/// Zero-copy borrowed recurrent bank transition tables.
pub(crate) enum RecurrentUploadView<'a> {
    Batch {
        actual_slots: usize,
        segments: &'a [[i32; 2]],
        bank: &'a [i32],
        previous_tape: &'a [i32],
        following_bank: &'a [i32],
        stop: &'a [i32],
    },
    Packed {
        slot_segments: &'a [[i32; 2]],
        banks: &'a [RecurrentBankStep],
    },
}

impl<'a> RecurrentUploadView<'a> {
    #[inline]
    pub(crate) fn slots(&self) -> usize {
        match self {
            Self::Batch { actual_slots, .. } => *actual_slots,
            Self::Packed { banks, .. } => banks.len(),
        }
    }
}

/// Zero-copy borrowed view of all per-step metadata required by
/// [`StepScratchBuffers::upload_step_view`] and step submission.
///
/// Constructed with zero allocations from either [`TargetLaunchCore`] (on the
/// production [`super::DecoderProgram::submit`] hot path) or
/// [`StepLaunchMetadata`] (on direct [`super::DecoderProgram::execute_step`]
/// calls).
pub(crate) struct StepUploadView<'a> {
    pub plan_key: StepPlanKey,
    pub row_class: RowClass,
    pub actual_rows: usize,
    pub tokens: TokenInputView<'a>,
    pub positions: &'a [[i32; 4]],
    pub history_domains: HistoryDomainsView<'a>,
    pub recurrent: RecurrentUploadView<'a>,
    pub out_rows: &'a [i32],
    pub feature_rows: &'a [i32],
    pub select_rows: &'a [i32],
    pub draws: &'a [[u32; 6]],
    pub shaping: &'a [[f32; SHAPING_WIDTH]],
    pub history: &'a [[i32; HISTORY_WIDTH]],
    pub mask_rows: &'a [i32],
    pub mask_words: usize,
    pub mask_count: usize,
}

impl<'a> StepUploadView<'a> {
    /// Borrow directly from a validated [`TargetLaunchCore`] with zero `Vec`
    /// clones or heap allocations.
    pub(crate) fn from_launch(launch: &'a TargetLaunchCore) -> Self {
        let upload = launch.batch().upload();
        let tokens = match launch.tokens() {
            TargetTokens::Host(_) => TokenInputView::Host(upload.tokens),
            TargetTokens::Selected {
                selected, guesses, ..
            } => TokenInputView::DeviceSelected {
                selected,
                guesses: guesses.as_ref(),
            },
        };
        Self::from_batch(upload, tokens)
    }

    pub(crate) fn from_batch(
        upload: magnitude_batching::TargetBatchUpload<'a>,
        tokens: TokenInputView<'a>,
    ) -> Self {
        let row_class = RowClass::from_launch_class(upload.class);
        let plan_key = StepPlanKey::from_launch_class(upload.class);
        Self {
            plan_key,
            row_class,
            actual_rows: upload.actual_rows,
            tokens,
            positions: upload.coordinates,
            history_domains: HistoryDomainsView::Batch(upload.histories),
            recurrent: RecurrentUploadView::Batch {
                actual_slots: upload.actual_slots,
                segments: upload.segments,
                bank: upload.bank,
                previous_tape: upload.previous_tape,
                following_bank: upload.following_bank,
                stop: upload.stop,
            },
            out_rows: upload.out_rows,
            feature_rows: &[],
            select_rows: upload.select_rows,
            draws: upload.draws,
            shaping: upload.shaping,
            history: upload.history,
            mask_rows: upload.mask_rows,
            mask_words: upload.mask_words,
            mask_count: upload.mask_count,
        }
    }

    /// Borrow directly from an owned [`StepLaunchMetadata`] with zero clones.
    pub(crate) fn from_metadata(metadata: &'a StepLaunchMetadata) -> Self {
        let tokens = match &metadata.tokens {
            TokenInput::Host(t) => TokenInputView::Host(t.as_slice()),
            TokenInput::DeviceSelected { selected, guesses } => {
                TokenInputView::DeviceSelected {
                    selected,
                    guesses: guesses.as_ref(),
                }
            }
        };
        Self {
            plan_key: metadata.plan_key,
            row_class: metadata.row_class,
            actual_rows: metadata.actual_rows,
            tokens,
            positions: metadata.positions.as_slice(),
            history_domains: HistoryDomainsView::Packed(metadata.history_domains.as_slice()),
            recurrent: RecurrentUploadView::Packed {
                slot_segments: metadata.slot_segments.as_slice(),
                banks: metadata.recurrent_banks.as_slice(),
            },
            out_rows: metadata.readout.out_rows.as_slice(),
            feature_rows: metadata.readout.feature_rows.as_slice(),
            select_rows: metadata.readout.select_rows.as_slice(),
            draws: metadata.readout.draws.as_slice(),
            shaping: metadata.readout.shaping.as_slice(),
            history: metadata.readout.history.as_slice(),
            mask_rows: metadata.readout.mask_rows.as_slice(),
            mask_words: metadata.readout.mask_words,
            mask_count: metadata.readout.mask_count,
        }
    }

    /// Validate readout/selection inputs fail-closed and compute the single
    /// authoritative [`AdmittedSelectionPlan`] for this step.
    pub(crate) fn admit_selection(
        &self,
        decoder: &Decoder,
        plan: &TargetProgramPlan,
    ) -> Result<AdmittedSelectionPlan, String> {
        self.admit_selection_with_masks(decoder, plan, &[])
    }

    pub(crate) fn admit_selection_with_masks(
        &self,
        decoder: &Decoder,
        plan: &TargetProgramPlan,
        masks: &[Arc<[u32]>],
    ) -> Result<AdmittedSelectionPlan, String> {
        if let HistoryDomainsView::Packed(tables) = &self.history_domains {
            if self.plan_key.row_class != self.row_class {
                return Err("packed row class disagrees with step key".into());
            }
            picked::admit_spans(plan, self.row_class, tables)?;
        }
        if let TokenInputView::DeviceSelected {
            guesses: Some(guesses),
            ..
        } = self.tokens
        {
            validate_speculative_guesses(guesses, self.plan_key.row_class.rows())?;
        }
        let selection = AdmittedSelectionPlan::admit_with_masks(
            decoder,
            plan,
            self.plan_key.row_class,
            self.plan_key.demand(),
            self.out_rows,
            self.feature_rows,
            self.select_rows,
            self.shaping,
            self.history,
            self.mask_rows,
            masks,
            self.mask_words,
            self.mask_count,
        )?;
        if selection.mode == SelectionMode::RankMax && self.draws.iter().any(|draw| draw[0] != 0) {
            return Err("mesh greedy reduction does not accept random draws".into());
        }
        Ok(selection)
    }
}

/// Fail-closed validation for device-selected speculative `guesses` tensors
/// (`FrontOutput::next_guesses`): must be `[capacity_rows, 2]` i32 `(guess, kind)`.
#[inline]
pub(crate) fn validate_speculative_guesses(
    guesses: &GraphOutputTensor,
    capacity_rows: usize,
) -> Result<(), String> {
    let expected = [capacity_rows as u64, 2];
    if guesses.element() != Element::i32() || guesses.extents() != expected {
        return Err(format!(
            "target invalid speculative guesses: expected {:?} i32, got {:?} {}",
            expected,
            guesses.extents(),
            guesses.element().name()
        ));
    }
    Ok(())
}

/// Single-owner `attention_project` spec for a Mamba-2 `StateSpace` mixer
/// (query-only projection `z | x | B | C | dt` with optional input RMS norm
/// and optional second-level accumulator scale).
pub(crate) fn state_space_project_spec(
    binding: &crate::StateSpaceBinding,
    has_input_norm: bool,
    has_query_scale: bool,
    precision: PrecisionContract,
) -> entries::attention_project::Spec {
    entries::attention_project::Spec {
        mode: entries::attention_project::ProjectMode::Full,
        a: binding.activation,
        nw: binding.norm,
        y: binding.activation,
        iy: binding.activation,
        qw: binding.projection,
        gw: binding.projection,
        kw: binding.projection,
        vw: binding.projection,
        iqw: binding.projection,
        ikw: binding.projection,
        has_input_norm,
        has_query_weight: true,
        has_gate_weight: false,
        has_key_weight: false,
        has_value_weight: false,
        has_indexer_query_weight: false,
        has_indexer_key_weight: false,
        has_query_scale,
        has_gate_scale: false,
        has_key_scale: false,
        has_value_scale: false,
        has_query_bound: false,
        has_gate_bound: false,
        has_key_bound: false,
        has_value_bound: false,
        has_query_out: true,
        has_gate_out: false,
        has_key_out: false,
        has_value_out: false,
        has_indexer_query_out: false,
        has_indexer_key_out: false,
        precision,
    }
}

/// Single-owner `state_space` kernel spec for a Mamba-2 `StateSpace` mixer.
pub(crate) fn state_space_step_spec(
    binding: &crate::StateSpaceBinding,
    precision: PrecisionContract,
) -> entries::state_space::Spec {
    entries::state_space::Spec {
        a: binding.activation,
        precision,
    }
}

/// Single-owner `state_space_gate` kernel spec for a Mamba-2 `StateSpace` mixer.
pub(crate) fn state_space_gate_spec(
    binding: &crate::StateSpaceBinding,
    precision: PrecisionContract,
) -> entries::state_space_gate::Spec {
    entries::state_space_gate::Spec {
        a: binding.activation,
        precision,
    }
}

/// Single-owner `attention_output` spec for a Mamba-2 `StateSpace` mixer.
pub(crate) fn state_space_output_spec(
    binding: &crate::StateSpaceBinding,
    has_output_scale: bool,
    precision: PrecisionContract,
) -> entries::attention_output::Spec {
    compiled_ops::attention_output_spec(
        binding.activation,
        binding.output,
        false,
        has_output_scale,
        precision,
    )
}

/// Reusable host-side staging buffers owned by [`StepScratchBuffers`] so
/// steady-state [`StepScratchBuffers::upload_step_view`] performs zero host
/// heap allocations.
#[derive(Default)]
pub(crate) struct HostStagingBuffers {
    bytes: Vec<u8>,
    tokens: Vec<u32>,
    media_mask: Vec<i32>,
    embedding_i32: Vec<i32>,
    embedding_tokens: Vec<u32>,
    u32_a: Vec<u32>,
    u32_b: Vec<u32>,
    u32_c: Vec<u32>,
    u32_d: Vec<u32>,
    u64_a: Vec<u64>,
    u64_b: Vec<u64>,
}

// ---------------------------------------------------------------------------
// Pre-allocated per-row-class scratch & upload tensors
// ---------------------------------------------------------------------------

/// Logical tag identifying a physical scratch backing in `StepScratchBuffers`
/// that can be omitted from allocation when every wire using it is elided inside
/// fused Option C regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ElidableWireTag {
    StreamMixLow,
    StreamMixInverse,
    DenseInter { features: u64 },
    ShortConvProj { channels: u64 },
    GatedDeltaProj { nk: u64, nv: u64, width: u64 },
    NGramScales { heads: u64, width: u64, streams: u64, hidden: u64 },
}

pub(crate) type ElidedScratchSet = HashSet<ElidableWireTag>;

#[derive(Clone)]
pub(crate) struct ShortConvScratch<T = Tensor> {
    pub proj: Option<T>,
    pub out_2d: T,
    pub out_3d: T,
}

/// Every independently sized projection participates in reuse. Two layers can
/// have identical KV geometry but different query ranks and value head widths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct AttentionScratchKey {
    kv_heads: u64,
    group: u64,
    width: u64,
    interleaved: u64,
    separate: u64,
    rank: Option<u64>,
    absorbed: Option<u64>,
    grouped: Option<(u64, u64)>,
}

impl AttentionScratchKey {
    pub(super) fn new(b: &crate::AttentionBinding) -> Self {
        let w = b.shape.widths;
        Self {
            kv_heads: w.kv_heads,
            group: w.group,
            width: w.width,
            interleaved: b.shape.interleaved_gate(),
            separate: b.shape.separate_gate(),
            rank: b.low_rank_query.map(|r| r.rank),
            absorbed: b.absorbed().map(|s| s.shape.width),
            grouped: b.grouped.map(|o| (o.shape.groups, o.shape.rank)),
        }
    }
}

#[derive(Clone)]
pub(crate) struct AttentionScratch<T = Tensor> {
    pub rank: Option<compiled_ops::QueryRankScratch<T>>,
    pub projected: Option<T>,
    pub q_2d: T,
    pub q_4d: T,
    pub k_2d: T,
    pub k_3d: T,
    pub v_2d: T,
    pub v_3d: T,
    pub gate_2d: Option<T>,
    pub gate_4d: Option<T>,
    pub attended_4d: T,
    /// The final output weight reads either attended heads or the
    /// grouped projection in its original order, flattened for stream tails.
    pub output_input: T,
    pub output_input_flat: T,
    /// `[W] f32` unit vector (`1.0`) for unweighted RMS value normalization (`ValueNorm::RmsUnweighted`).
    pub unit_value_norm: Option<T>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DeltaShape {
    pub nk: u64,
    pub nv: u64,
    pub width: u64,
    pub ranks: Option<[u64; 2]>,
}

impl From<crate::RecurrentBinding> for DeltaShape {
    fn from(b: crate::RecurrentBinding) -> Self {
        Self {
            nk: b.key_heads,
            nv: b.value_heads,
            width: b.width,
            ranks: match b.form {
                crate::RecurrentForm::PerHead => None,
                crate::RecurrentForm::PerChannel { gate_rank, alpha_rank, .. } => Some([gate_rank, alpha_rank]),
            },
        }
    }
}

impl DeltaShape {
    pub fn projected_cols(self) -> u64 {
        let [gate, alpha] = self.ranks.unwrap_or([self.nv * self.width, self.nv]);
        (2 * self.nk + self.nv) * self.width + gate + alpha + self.nv
    }
}

#[derive(Clone)]
enum DeltaProjection<T> {
    Packed(Option<T>),
    PerChannel {
        qkv: T,
        gate_rank: T,
        alpha_rank: T,
        beta: T,
        gate: T,
        decay: T,
    },
}

#[derive(Clone)]
pub(crate) struct GatedDeltaScratch<T = Tensor> {
    proj: DeltaProjection<T>,
    pub out_3d: T,
    /// `[M, 1, NV * W]` view for `project_rows` when streaming into HyperConnections.
    pub out_1_3d: T,
}

#[derive(Clone)]
pub(crate) struct StateSpaceScratch<T = Tensor> {
    /// `[M, J] A` where `J = 2 * NH * P + 2 * G * N + NH`.
    pub proj: T,
    /// `[M, NH, P] A` output of `state_space`.
    pub mixed_3d: T,
    /// `[M, NH, P] A` output of `state_space_gate`.
    pub gated_3d: T,
    /// `[M, 1, NH * P] A` view for `project_rows` when streaming into HyperConnections.
    pub gated_1_3d: T,
}

#[derive(Clone)]
pub(crate) struct DenseScratch<T = Tensor> {
    pub inter_2d: Option<T>,
    pub inter_3d: Option<T>,
}

#[derive(Clone)]
pub(crate) struct RoutedPrefillScratch<T = Tensor> {
    #[allow(dead_code)]
    pub b_cap: u64,
    pub counts: T,
    pub order: T,
    pub inverse: T,
    pub blocks: T,
    pub used: T,
    pub placement: T,
    pub expert_output: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RoutedScratchShape {
    experts: u64,
    selected: u64,
    features: u64,
    shared: u64,
    latent: Option<u64>,
    rotated: bool,
    expert_norm: bool,
    streamed: bool,
}

impl RoutedScratchShape {
    fn for_block(block: &crate::TargetBlockProgramSlot) -> Option<Self> {
        let (experts, selected, features, shared, latent, rotated, expert_norm) = match block.feed_forward()? {
            FeedForwardProgramSlot::Dense(_) => return None,
            FeedForwardProgramSlot::Routed(b) => (
                b.local_experts, b.selected, b.features, b.shared, None, false, false,
            ),
            FeedForwardProgramSlot::GeneralRouted(b)
            | FeedForwardProgramSlot::Parallel(crate::ParallelBinding { routed: b, .. }) => (
                b.shape.local_experts,
                b.shape.selected,
                b.shape.intermediate,
                b.shape.shared.map_or(0, |(width, _)| width),
                b.latent.map(|_| b.shape.expert_hidden),
                b.shape.input_basis,
                b.expert_output_norm.is_some(),
            ),
        };
        Some(Self {
            experts,
            selected,
            features,
            shared,
            latent,
            rotated,
            expert_norm,
            streamed: block.bank().is_some_and(|(_, bank)| !bank.resident),
        })
    }
}

#[derive(Clone)]
pub(crate) struct SiteScratch<T = Tensor> {
    pub(crate) rows: T,
    pub(crate) assignments: T,
    pub(crate) routes: T,
    pub(crate) scores: T,
    pub(crate) output: T,
    pub(crate) published: Option<T>,
}

#[derive(Clone)]
pub(crate) struct RoutedScratch<T = Tensor> {
    pub(crate) site: Option<SiteScratch<T>>,
    pub normalized: T,
    pub routes: T,
    /// Global choices remain available to probes and to the file service.
    local: Option<T>,
    sources: Option<T>,
    pub scores: T,
    pub coefficient: T,
    pub latent_input: Option<T>,
    pub latent_zero: Option<T>,
    pub latent_sum: Option<T>,
    pub rotated_input: Option<T>,
    pub rotated_product: Option<T>,
    pub published: Option<T>,
    pub normalized_output: Option<T>,
    pub expert_product: Option<T>,
    pub shared_product: Option<T>,
    pub prefill: Option<RoutedPrefillScratch<T>>,
}

#[derive(Clone)]
pub(crate) struct StreamsScratch<T = Tensor> {
    pub streams_a_2d: T,
    pub streams_a_3d: T,
    pub streams_b_3d: T,
    pub repeat_scales: T,
    mix: StreamMixScratch<T>,
    pub inject: T,
    pub mixer_proj_f32: T,
    pub mixer_proj_3d: T,
}

#[derive(Clone)]
enum StreamMixScratch<T> {
    LowRank { low: Option<T>, inverse: Option<T> },
    Sinkhorn { comb: T, carried: Option<CarriedStreams<T>> },
}

#[derive(Clone)]
struct CarriedStreams<T> {
    // The first site of every invocation reads the immutable one-hot seed.
    // Neither of the two mutable turns can supply it after replay.
    initial: T,
    a: T,
    b: T,
}

#[derive(Clone)]
pub(crate) struct NGramScratch<T = Tensor> {
    pub rows_2d: T,
    pub rows_1d: T,
    pub gathered_2d: T,
    pub gathered_3d: T,
    pub key_3d: T,
    pub key_s_3d: T,
    pub value_3d: T,
    pub value_2d: T,
    pub scales: Option<T>,
}

#[derive(Clone)]
pub(crate) struct AttentionSelectionScratch<T = Tensor> {
    pub indexer_q_2d: T,
    pub indexer_q_3d: T,
    pub indexer_k_2d: T,
    pub auxiliary: compiled_ops::SelectionAuxiliary<T>,
    pub latent: T,
    pub latent_rows: T,
    pub latent_coordinates: T,
    pub scores: T,
    pub picks: T,
    pub bitmap: T,
    pub units: T,
}

pub(crate) struct DomainUploadScratch<T = Tensor> {
    pub visible_cap: T,
    pub visible: T,
    pub visible_segments: usize,
    pub fresh_cap: T,
    pub fresh: T,
    pub destinations_cap: T,
    pub destinations: T,
    /// `[M] u32` sum of visible span lengths per row (complete units for Block domains).
    pub complete_cap: T,
    pub complete: T,
    /// `[M, 1] u64` packed `Range(0, complete[r])` per row for `rows_topk` over unit ordinals.
    pub unit_ranges_cap: T,
    pub unit_ranges: T,
    /// Pre-sliced `(start, len) -> view` leading slices of `visible` and
    /// `complete` for row-tiled sparse-indexer chunks (`tile_rows < total_rows`),
    /// refreshed whenever `visible` / `complete` is allocated, resized, or
    /// sliced to `active_m`.
    pub visible_tiles: HashMap<(u64, u64), T>,
    pub complete_tiles: HashMap<(u64, u64), T>,
}

type HistoryDomainTiles<T> = (HashMap<(u64, u64), T>, HashMap<(u64, u64), T>);

fn build_history_domain_tiles<T: ActiveView>(
    visible: &T,
    complete: &T,
    picked: &HashMap<usize, compiled_ops::PickedScratch<T>>,
    active_m: u64,
) -> Result<HistoryDomainTiles<T>, String> {
    let mut visible_tiles = HashMap::new();
    let mut complete_tiles = HashMap::new();
    for s in picked.values() {
        let chunks = s.chunks();
        if chunks <= 1 {
            continue;
        }
        let tile_rows = s.tile_rows;
        for chunk in 0..chunks {
            let start = (u64::from(chunk) * tile_rows).min(active_m);
            let end = (start + tile_rows).min(active_m);
            let len = end - start;
            let key = (start, len);
            if !visible_tiles.contains_key(&key) {
                visible_tiles.insert(key, visible.slice_rows(start, len)?);
                complete_tiles.insert(key, complete.slice_rows(start, len)?);
            }
        }
    }
    Ok((visible_tiles, complete_tiles))
}

fn refresh_history_domain_tiles<T: ActiveView>(
    dom: &mut DomainUploadScratch<T>,
    picked: &HashMap<usize, compiled_ops::PickedScratch<T>>,
    active_m: u64,
) -> Result<(), String> {
    let (visible_tiles, complete_tiles) =
        build_history_domain_tiles(&dom.visible, &dom.complete, picked, active_m)?;
    dom.visible_tiles = visible_tiles;
    dom.complete_tiles = complete_tiles;
    Ok(())
}

pub(crate) struct RecurrentUploadScratch<T = Tensor> {
    pub slots: usize,
    pub segments: T,
    pub stop: T,
    pub previous_bank: T,
    pub previous_tape: T,
    pub following_bank: T,
}

/// Reusable intermediate buffers for certified 3-level progressive readout
/// (`readout_top_rows -> readout_refine_rows -> readout_exact_rows`, `O <= 8`).
pub(crate) struct ProgressiveReadoutScratch<T = Tensor> {
    pub rows: usize,
    pub features: T,
    pub coarse: T,
    pub fine: T,
    pub threshold_a: T,
    pub threshold_b: T,
    pub length: T,
}

impl ProgressiveReadoutScratch {
    fn allocate(charges: &Charges, decoder: &Decoder, rows: usize) -> Result<Self, StorageFailure> {
        storage::progressive(charges, decoder, rows)
    }
}

/// Demand-scoped readout output tensors leased from [`StepOutputPool`] so
/// returned [`crate::TargetOutput`] never aliases a subsequent step while
/// steady-state steps reuse buffers with zero per-step allocations.
pub(crate) struct StepOutputBuffers<T = Tensor> {
    pub out_row_count: usize,
    pub feature_row_count: usize,
    pub select_row_count: usize,
    pub token_row_count: usize,
    pub features: Option<T>,
    pub logits: Option<T>,
    pub sampled_tokens: Option<T>,
    pub sampled_status: Option<T>,
    /// Packed (token, status) i32 for sampling, or (score bits, token) u32
    /// written directly by the mesh's exact local maximum.
    pub selected_packed: Option<T>,
    /// `[token_row_count] Option<Index<V>>` rows for host-token
    /// selecting steps (`TargetReadoutGraphResult::token_rows`).
    pub token_rows: Option<T>,
}

impl StepOutputBuffers {
    pub(crate) fn allocate(
        charges: &Charges,
        decoder: &Decoder,
        plan: &TargetProgramPlan,
        demand: Demand,
        selection: AdmittedSelectionPlan,
    ) -> Result<Self, StorageFailure> {
        storage::outputs(
            charges,
            decoder,
            plan,
            demand,
            selection.mode,
            selection.out_rows_count,
            selection.feature_rows_count,
            selection.select_rows_count,
            selection.out_rows_count.max(selection.select_rows_count),
        )
    }

    fn matches(
        &self,
        demand: Demand,
        selection: AdmittedSelectionPlan,
        token_row_count: usize,
    ) -> bool {
        self.out_row_count == selection.out_rows_count.max(1)
            && self.feature_row_count == selection.feature_rows_count.max(1)
            && self.select_row_count == selection.select_rows_count.max(1)
            && self.token_row_count == token_row_count.max(1)
            && self.features.is_some() == demand.computes_features()
            && self.logits.is_some() == demand.computes_logits()
            && self.selected_packed.is_some() == selection.mode.selects()
            && self.sampled_tokens.is_some() == selection.mode.samples()
    }
}

const MAX_POOLED_OUTPUT_BUFFERS: usize = 4;

/// Per-row-class reusable pool of [`StepOutputBuffers`].
#[derive(Clone, Default)]
pub(crate) struct StepOutputPool {
    idle: Arc<Mutex<Vec<StepOutputBuffers>>>,
}

impl StepOutputPool {
    pub(super) fn discard_idle(&self) {
        self.idle.lock().expect("step output pool lock").clear();
    }

    pub(crate) fn acquire(
        &self,
        charges: &Charges,
        decoder: &Decoder,
        plan: &TargetProgramPlan,
        demand: Demand,
        selection: AdmittedSelectionPlan,
        token_row_count: usize,
    ) -> Result<StepOutputLease, crate::SubmitError> {
        if let Ok(mut guard) = self.idle.lock() {
            if let Some(idx) = guard
                .iter()
                .position(|b| b.matches(demand, selection, token_row_count))
            {
                let buffers = guard.swap_remove(idx);
                return Ok(StepOutputLease {
                    buffers: Some(buffers),
                    pool: Arc::clone(&self.idle),
                });
            }
        }
        let buffers = storage::outputs(
            charges,
            decoder,
            plan,
            demand,
            selection.mode,
            selection.out_rows_count,
            selection.feature_rows_count,
            selection.select_rows_count,
            token_row_count,
        )?;
        Ok(StepOutputLease {
            buffers: Some(buffers),
            pool: Arc::clone(&self.idle),
        })
    }
}

/// RAII lease over a [`StepOutputBuffers`] returned to [`StepOutputPool`]
/// once all referencing [`GraphOutputTensor`]s and pending selections drop.
pub(crate) struct StepOutputLease {
    buffers: Option<StepOutputBuffers>,
    pool: Arc<Mutex<Vec<StepOutputBuffers>>>,
}

impl StepOutputLease {
    pub(crate) fn buffers(&self) -> &StepOutputBuffers {
        self.buffers
            .as_ref()
            .expect("StepOutputLease buffers alive until Drop")
    }
}

impl Drop for StepOutputLease {
    fn drop(&mut self) {
        if let Some(buffers) = self.buffers.take() {
            if let Ok(mut guard) = self.pool.lock() {
                if guard.len() < MAX_POOLED_OUTPUT_BUFFERS {
                    guard.push(buffers);
                }
            }
        }
    }
}

/// Reusable per-row-class device scratch and per-step metadata upload tensors.
/// Full-capacity (`capacity_rows`) backing tensors for all `M`-dimensioned
/// scratch buffers, lazily snapshotted on the first partial-row `Direct` step
/// so subsequent steps can re-slice to any `1..=capacity_rows` in zero
/// allocations without ever losing full capacity.
struct StepScratchCapacityBacking<T> {
    embedded: T,
    hidden_a: T,
    hidden_b: T,
    hidden_a_3d: T,
    hidden_b_3d: T,
    tail_proj_f32: T,
    tail_proj_3d: T,
    short_conv: HashMap<u64, ShortConvScratch<T>>,
    attention: HashMap<AttentionScratchKey, AttentionScratch<T>>,
    attention_selection: HashMap<(u64, u64, u64, u64), AttentionSelectionScratch<T>>,
    picked: HashMap<usize, compiled_ops::PickedScratch<T>>,
    gated_delta: HashMap<DeltaShape, GatedDeltaScratch<T>>,
    state_space: HashMap<(u64, u64, u64, u64), StateSpaceScratch<T>>,
    dense_inter: HashMap<u64, DenseScratch<T>>,
    routed: HashMap<RoutedScratchShape, RoutedScratch<T>>,
    parallel_dense_out: Option<T>,
    parallel_routed_out: Option<T>,
    zero_hidden: Option<T>,
    zero_hidden_3d: Option<T>,
    per_layer_gathered: Option<T>,
    per_layer_proj_3d: Option<T>,
    per_layer_proj_mlp: Option<T>,
    per_layer_rows: Option<T>,
    per_layer_inter: Option<T>,
    ngram: HashMap<(u64, u64, u64, u64), NGramScratch<T>>,
    streams: Option<StreamsScratch<T>>,
    block_attention: Option<BlockAttentionScratch<T>>,
    tokens: T,
    embedding_tokens: Option<T>,
    coordinates: T,
    media_mask: Option<T>,
    identity_rows: T,
}

trait ActiveView: Clone + storage::ScratchView {
    fn slice_rows(&self, start: u64, rows: u64) -> Result<Self, String>;
}

impl ActiveView for Tensor {
    fn slice_rows(&self, start: u64, rows: u64) -> Result<Self, String> {
        let end = start.checked_add(rows).ok_or("leading row range overflow")?;
        self.slice_leading(start, end)
            .map_err(|e| format!("slice leading rows to {rows}: {e}"))
    }
}

#[inline]
fn slice_leading_rows<T: ActiveView>(t: &T, active: u64, cap: u64) -> Result<T, String> {
    if active == cap {
        Ok(t.clone())
    } else {
        t.slice_rows(0, active)
    }
}

#[inline]
fn slice_opt_leading_rows<T: ActiveView>(
    t: &Option<T>,
    active: u64,
    cap: u64,
) -> Result<Option<T>, String> {
    match t {
        Some(tensor) => Ok(Some(slice_leading_rows(tensor, active, cap)?)),
        None => Ok(None),
    }
}

/// Allocated once per cached [`RowClass`] plan and updated via zero-alloc
/// `write_from_host` on steady-state steps.
pub(crate) struct StepScratchBuffers<T = Tensor, C = Charges> {
    /// Weak observations of the unique initial allocations, excluding aliases.
    initial_storage: Vec<seismic::TensorStorageObserver>,
    /// Device memory charge handle for allocating auxiliary per-template tensors
    /// (such as 1D `ExpertSlot` placement tables for streamed expert banks).
    pub(crate) charges: C,
    /// Allocated row capacity (`row_class.rows()`).
    pub capacity_rows: usize,
    /// Currently active row view count (`1..=capacity_rows`).
    pub rows: usize,
    backing: Option<Box<StepScratchCapacityBacking<T>>>,
    pub embedded: T,
    /// Source and residual slice for each conditioning node in this flight.
    pub(super) conditioning: Vec<(T, T)>,
    router_probes: Vec<probe::RouterProbeBuffers<T>>,
    pub hidden_a: T,
    pub hidden_b: T,
    pub hidden_a_3d: T,
    pub hidden_b_3d: T,
    /// `[M, H] f32` and `[M, 1, H] f32` scratch for `project_rows` before
    /// `post_norm_residual` / `gated_post_norm_residual` sublayer tails.
    pub tail_proj_f32: T,
    pub tail_proj_3d: T,
    pub short_conv: HashMap<u64, ShortConvScratch<T>>,
    pub attention: HashMap<AttentionScratchKey, AttentionScratch<T>>,
    pub attention_selection: HashMap<(u64, u64, u64, u64), AttentionSelectionScratch<T>>,
    pub picked: HashMap<usize, compiled_ops::PickedScratch<T>>,
    pub gated_delta: HashMap<DeltaShape, GatedDeltaScratch<T>>,
    pub state_space: HashMap<(u64, u64, u64, u64), StateSpaceScratch<T>>,
    pub dense_inter: HashMap<u64, DenseScratch<T>>,
    routed: HashMap<RoutedScratchShape, RoutedScratch<T>>,
    /// Optional parallel FFN (`DenseBesideRouted`) branch output scratch.
    pub parallel_dense_out: Option<T>,
    pub parallel_routed_out: Option<T>,
    pub zero_hidden: Option<T>,
    pub zero_hidden_3d: Option<T>,
    /// Optional per-layer input (PLE) scratch buffers.
    pub per_layer_gathered: Option<T>,
    pub per_layer_proj_3d: Option<T>,
    pub per_layer_proj_mlp: Option<T>,
    pub per_layer_rows: Option<T>,
    pub per_layer_inter: Option<T>,
    pub ngram: HashMap<(u64, u64, u64, u64), NGramScratch<T>>,
    pub streams: Option<StreamsScratch<T>>,
    pub block_attention: Option<BlockAttentionScratch<T>>,
    pub block_recurrent_slots: Vec<BlockRecurrentSlots>,
    // Per-step metadata upload tensors:
    pub tokens: T,
    /// Optional device-resident `Option<Index<V>>` (`[M] i32`) tensor from a
    /// preceding `SELECT` step consumed directly on device with zero host
    /// round-trip when the step is whole-resident. The caller retains the
    /// owning `GraphOutputTensor` lease on `TargetSubmission` until step
    /// retirement so `StepScratchBuffers` stays `Send + Sync`.
    pub device_selected_tokens: Option<T>,
    /// Physical slot indices `[M] i32` for streamed/indirect embedding tables
    /// (`None` when the embedding table is held whole and `tokens` indexes it
    /// directly).
    pub embedding_tokens: Option<T>,
    pub coordinates: T,
    /// Per-row media indicator (`[M] i32`: `1` on conditioning/media overlay rows,
    /// `0` elsewhere), allocated once per `RowClass` when `plan.has_media_mask()`.
    pub media_mask: Option<T>,
    pub identity_rows: T,
    pub out_rows: T,
    pub out_rows_len: usize,
    pub feature_rows: Option<T>,
    pub feature_rows_len: usize,
    pub select_rows: Option<T>,
    pub select_rows_len: usize,
    pub draws: T,
    pub draws_len: usize,
    pub temperature: T,
    pub temperature_len: usize,
    pub mask: Option<T>,
    pub mask_rows_cap: usize,
    pub mask_words_cap: usize,
    pub shaping_params: Option<T>,
    pub shaping_params_len: usize,
    pub shaping_history: Option<T>,
    pub shaping_history_len: usize,
    pub selection_logits: Option<T>,
    pub selection_logits_rows: usize,
    pub progressive: Option<ProgressiveReadoutScratch<T>>,
    /// Tiny 1-element placeholder returned in `TargetReadoutGraphResult.features`
    /// when `Demand::SELECT` runs without `Demand::FEATURES`.
    pub dummy_features: T,
    pub history_domains: Vec<DomainUploadScratch<T>>,
    pub recurrent: Option<RecurrentUploadScratch<T>>,
    staging: HostStagingBuffers,
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_range_u64(start: u32, end: u32) -> u64 {
    (start as u64) | ((end as u64) << 32)
}

fn stage_u32_bytes<'a>(buf: &'a mut Vec<u8>, vals: &[u32]) -> &'a [u8] {
    buf.clear();
    buf.reserve(vals.len() * 4);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.as_slice()
}

fn stage_u64_bytes<'a>(buf: &'a mut Vec<u8>, vals: &[u64]) -> &'a [u8] {
    buf.clear();
    buf.reserve(vals.len() * 8);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.as_slice()
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn separate_gate_width<T>(gate: GateSpec<T>, head_width: u64) -> Option<u64> {
    match gate {
        GateSpec::None | GateSpec::Interleaved => None,
        GateSpec::Separate(SeparateGate::Head, _) => Some(1),
        GateSpec::Separate(SeparateGate::Element, _) => Some(head_width),
    }
}

struct StagedHistoryDomainViews<T> {
    visible: T,
    fresh: T,
    destinations: T,
    complete: T,
    unit_ranges: T,
    visible_tiles: HashMap<(u64, u64), T>,
    complete_tiles: HashMap<(u64, u64), T>,
}

struct StagedActiveViews<T> {
    views: StepScratchCapacityBacking<T>,
    history_domains: Vec<StagedHistoryDomainViews<T>>,
}

// The served row count may belong to a smaller regime. Slice the original
// layout transactionally in both phases so that routed prefill slots and
// aliases stay identical and no partial view mutation can ever survive a
// mid-slice or certification error.
impl<T, C> StepScratchBuffers<T, C> {
    fn ensure_capacity_backing(&mut self)
    where
        T: Clone,
    {
        if self.backing.is_none() {
            debug_assert_eq!(self.rows, self.capacity_rows);
            self.backing = Some(Box::new(StepScratchCapacityBacking {
                embedded: self.embedded.clone(),
                hidden_a: self.hidden_a.clone(),
                hidden_b: self.hidden_b.clone(),
                hidden_a_3d: self.hidden_a_3d.clone(),
                hidden_b_3d: self.hidden_b_3d.clone(),
                tail_proj_f32: self.tail_proj_f32.clone(),
                tail_proj_3d: self.tail_proj_3d.clone(),
                short_conv: self.short_conv.clone(),
                attention: self.attention.clone(),
                attention_selection: self.attention_selection.clone(),
                picked: self.picked.clone(),
                gated_delta: self.gated_delta.clone(),
                state_space: self.state_space.clone(),
                dense_inter: self.dense_inter.clone(),
                routed: self.routed.clone(),
                parallel_dense_out: self.parallel_dense_out.clone(),
                parallel_routed_out: self.parallel_routed_out.clone(),
                zero_hidden: self.zero_hidden.clone(),
                zero_hidden_3d: self.zero_hidden_3d.clone(),
                per_layer_gathered: self.per_layer_gathered.clone(),
                per_layer_proj_3d: self.per_layer_proj_3d.clone(),
                per_layer_proj_mlp: self.per_layer_proj_mlp.clone(),
                per_layer_rows: self.per_layer_rows.clone(),
                per_layer_inter: self.per_layer_inter.clone(),
                ngram: self.ngram.clone(),
                streams: self.streams.clone(),
                block_attention: self.block_attention.clone(),
                tokens: self.tokens.clone(),
                embedding_tokens: self.embedding_tokens.clone(),
                coordinates: self.coordinates.clone(),
                media_mask: self.media_mask.clone(),
                identity_rows: self.identity_rows.clone(),
            }));
        }
    }

    /// Compute every `M`-dimensioned view slice for `active_rows` into a
    /// temporary [`StagedActiveViews`] without mutating `self`. Any fallible
    /// slice failure leaves every view field on `self` untouched.
    fn stage_active_views(&self, active_rows: usize) -> Result<StagedActiveViews<T>, String>
    where
        T: ActiveView,
    {
        if active_rows == 0 || active_rows > self.capacity_rows {
            return Err(format!(
                "invalid active_rows {active_rows} for scratch capacity {}: must be in 1..={}",
                self.capacity_rows, self.capacity_rows
            ));
        }
        let target = active_rows;
        let m = target as u64;
        let cap = self.capacity_rows as u64;
        let b = self
            .backing
            .as_ref()
            .expect("capacity backing snapshotted before stage_active_views");

        let embedded = slice_leading_rows(&b.embedded, m, cap)?;
        let block_attention = match (&b.block_attention, &self.block_attention) {
            (Some(src), Some(cur)) => {
                let mut dst = cur.clone();
                dst.slice_from(src, m, cap)?;
                Some(dst)
            }
            _ => self.block_attention.clone(),
        };
        let hidden_a = slice_leading_rows(&b.hidden_a, m, cap)?;
        let hidden_b = slice_leading_rows(&b.hidden_b, m, cap)?;
        let hidden_a_3d = slice_leading_rows(&b.hidden_a_3d, m, cap)?;
        let hidden_b_3d = slice_leading_rows(&b.hidden_b_3d, m, cap)?;
        let tail_proj_f32 = slice_leading_rows(&b.tail_proj_f32, m, cap)?;
        let tail_proj_3d = slice_leading_rows(&b.tail_proj_3d, m, cap)?;

        let mut short_conv = HashMap::with_capacity(self.short_conv.len());
        for (&k, cur) in &self.short_conv {
            let mut dst = cur.clone();
            if let Some(src) = b.short_conv.get(&k) {
                dst.proj = slice_opt_leading_rows(&src.proj, m, cap)?;
                dst.out_2d = slice_leading_rows(&src.out_2d, m, cap)?;
                dst.out_3d = slice_leading_rows(&src.out_3d, m, cap)?;
            }
            short_conv.insert(k, dst);
        }

        let mut attention = HashMap::with_capacity(self.attention.len());
        for (&k, cur) in &self.attention {
            let mut dst = cur.clone();
            if let Some(src) = b.attention.get(&k) {
                if let Some(rank) = &src.rank {
                    dst.rank = Some(compiled_ops::QueryRankScratch {
                        down: slice_leading_rows(&rank.down, m, cap)?,
                        wide: slice_leading_rows(&rank.wide, m, cap)?,
                    });
                }
                dst.projected = slice_opt_leading_rows(&src.projected, m, cap)?;
                dst.q_2d = slice_leading_rows(&src.q_2d, m, cap)?;
                dst.q_4d = slice_leading_rows(&src.q_4d, m, cap)?;
                dst.k_2d = slice_leading_rows(&src.k_2d, m, cap)?;
                dst.k_3d = slice_leading_rows(&src.k_3d, m, cap)?;
                dst.v_2d = slice_leading_rows(&src.v_2d, m, cap)?;
                dst.v_3d = slice_leading_rows(&src.v_3d, m, cap)?;
                dst.gate_2d = slice_opt_leading_rows(&src.gate_2d, m, cap)?;
                dst.gate_4d = slice_opt_leading_rows(&src.gate_4d, m, cap)?;
                dst.attended_4d = slice_leading_rows(&src.attended_4d, m, cap)?;
                dst.output_input = slice_leading_rows(&src.output_input, m, cap)?;
                dst.output_input_flat = slice_leading_rows(&src.output_input_flat, m, cap)?;
            }
            attention.insert(k, dst);
        }

        let mut attention_selection = HashMap::with_capacity(self.attention_selection.len());
        for (&k, cur) in &self.attention_selection {
            let mut dst = cur.clone();
            if let Some(src) = b.attention_selection.get(&k) {
                dst.indexer_q_2d = slice_leading_rows(&src.indexer_q_2d, m, cap)?;
                dst.indexer_q_3d = slice_leading_rows(&src.indexer_q_3d, m, cap)?;
                dst.indexer_k_2d = slice_leading_rows(&src.indexer_k_2d, m, cap)?;
                dst.auxiliary.gate = slice_opt_leading_rows(&src.auxiliary.gate, m, cap)?;
                dst.auxiliary.head_weights =
                    slice_opt_leading_rows(&src.auxiliary.head_weights, m, cap)?;
                dst.latent = slice_leading_rows(&src.latent, m, cap)?;
                dst.latent_rows = slice_leading_rows(&src.latent_rows, m, cap)?;
                dst.latent_coordinates = slice_leading_rows(&src.latent_coordinates, m, cap)?;
                dst.scores = slice_leading_rows(&src.scores, m, cap)?;
                dst.picks = slice_leading_rows(&src.picks, m, cap)?;
                dst.bitmap = slice_leading_rows(&src.bitmap, m, cap)?;
                dst.units = slice_leading_rows(&src.units, m, cap)?;
            }
            attention_selection.insert(k, dst);
        }

        let mut picked = self.picked.clone();
        picked::slice(&mut picked, &b.picked, m, cap)?;

        let mut gated_delta = HashMap::with_capacity(self.gated_delta.len());
        for (&k, cur) in &self.gated_delta {
            let mut dst = cur.clone();
            if let Some(src) = b.gated_delta.get(&k) {
                dst.proj = match &src.proj {
                    DeltaProjection::Packed(proj) => {
                        DeltaProjection::Packed(slice_opt_leading_rows(proj, m, cap)?)
                    }
                    DeltaProjection::PerChannel {
                        qkv,
                        gate_rank,
                        alpha_rank,
                        beta,
                        gate,
                        decay,
                    } => DeltaProjection::PerChannel {
                        qkv: slice_leading_rows(qkv, m, cap)?,
                        gate_rank: slice_leading_rows(gate_rank, m, cap)?,
                        alpha_rank: slice_leading_rows(alpha_rank, m, cap)?,
                        beta: slice_leading_rows(beta, m, cap)?,
                        gate: slice_leading_rows(gate, m, cap)?,
                        decay: slice_leading_rows(decay, m, cap)?,
                    },
                };
                dst.out_3d = slice_leading_rows(&src.out_3d, m, cap)?;
                dst.out_1_3d = slice_leading_rows(&src.out_1_3d, m, cap)?;
            }
            gated_delta.insert(k, dst);
        }

        let mut state_space = HashMap::with_capacity(self.state_space.len());
        for (&k, cur) in &self.state_space {
            let mut dst = cur.clone();
            if let Some(src) = b.state_space.get(&k) {
                dst.proj = slice_leading_rows(&src.proj, m, cap)?;
                dst.mixed_3d = slice_leading_rows(&src.mixed_3d, m, cap)?;
                dst.gated_3d = slice_leading_rows(&src.gated_3d, m, cap)?;
                dst.gated_1_3d = slice_leading_rows(&src.gated_1_3d, m, cap)?;
            }
            state_space.insert(k, dst);
        }

        let mut dense_inter = HashMap::with_capacity(self.dense_inter.len());
        for (&k, cur) in &self.dense_inter {
            let mut dst = cur.clone();
            if let Some(src) = b.dense_inter.get(&k) {
                dst.inter_2d = slice_opt_leading_rows(&src.inter_2d, m, cap)?;
                dst.inter_3d = slice_opt_leading_rows(&src.inter_3d, m, cap)?;
            }
            dense_inter.insert(k, dst);
        }

        let mut routed = HashMap::with_capacity(self.routed.len());
        for (&k, cur) in &self.routed {
            let RoutedScratchShape {
                experts, selected, ..
            } = k;
            let mut dst = cur.clone();
            if let Some(src) = b.routed.get(&k) {
                dst.normalized = slice_leading_rows(&src.normalized, m, cap)?;
                dst.routes = slice_leading_rows(&src.routes, m, cap)?;
                dst.local = slice_opt_leading_rows(&src.local, m, cap)?;
                dst.sources = slice_opt_leading_rows(&src.sources, m, cap)?;
                dst.scores = slice_leading_rows(&src.scores, m, cap)?;
                dst.coefficient = slice_leading_rows(&src.coefficient, m, cap)?;
                dst.latent_input = slice_opt_leading_rows(&src.latent_input, m, cap)?;
                dst.latent_zero = slice_opt_leading_rows(&src.latent_zero, m, cap)?;
                dst.latent_sum = slice_opt_leading_rows(&src.latent_sum, m, cap)?;
                dst.rotated_input = slice_opt_leading_rows(&src.rotated_input, m, cap)?;
                dst.rotated_product = slice_opt_leading_rows(&src.rotated_product, m, cap)?;
                dst.published = slice_opt_leading_rows(&src.published, m, cap)?;
                dst.expert_product = slice_opt_leading_rows(&src.expert_product, m, cap)?;
                dst.shared_product = slice_opt_leading_rows(&src.shared_product, m, cap)?;
                if let (Some(source), Some(active)) = (&src.site, &mut dst.site) {
                    active.rows = slice_leading_rows(&source.rows, m, cap)?;
                    active.assignments = slice_leading_rows(&source.assignments, m, cap)?;
                    active.routes = slice_leading_rows(&source.routes, m, cap)?;
                    active.scores = slice_leading_rows(&source.scores, m, cap)?;
                    active.output = slice_leading_rows(&source.output, m, cap)?;
                    active.published = slice_opt_leading_rows(&source.published, m, cap)?;
                }
                if let (Some(src_pre), Some(dst_pre)) = (&src.prefill, &mut dst.prefill) {
                    let active_b_cap =
                        routed_group_max_blocks(target, selected, experts).min(src_pre.b_cap);
                    dst.normalized_output = slice_opt_leading_rows(
                        &src.normalized_output,
                        active_b_cap,
                        src_pre.b_cap,
                    )?;
                    dst_pre.b_cap = active_b_cap;
                    dst_pre.order = slice_leading_rows(&src_pre.order, active_b_cap, src_pre.b_cap)?;
                    dst_pre.inverse = slice_leading_rows(&src_pre.inverse, m, cap)?;
                    dst_pre.blocks =
                        slice_leading_rows(&src_pre.blocks, active_b_cap, src_pre.b_cap)?;
                    dst_pre.expert_output =
                        slice_leading_rows(&src_pre.expert_output, active_b_cap, src_pre.b_cap)?;
                }
            }
            routed.insert(k, dst);
        }

        let parallel_dense_out = slice_opt_leading_rows(&b.parallel_dense_out, m, cap)?;
        let parallel_routed_out = slice_opt_leading_rows(&b.parallel_routed_out, m, cap)?;
        let zero_hidden = slice_opt_leading_rows(&b.zero_hidden, m, cap)?;
        let zero_hidden_3d = slice_opt_leading_rows(&b.zero_hidden_3d, m, cap)?;
        let per_layer_gathered = slice_opt_leading_rows(&b.per_layer_gathered, m, cap)?;
        let per_layer_proj_3d = slice_opt_leading_rows(&b.per_layer_proj_3d, m, cap)?;
        let per_layer_proj_mlp = slice_opt_leading_rows(&b.per_layer_proj_mlp, m, cap)?;
        let per_layer_rows = slice_opt_leading_rows(&b.per_layer_rows, m, cap)?;
        let per_layer_inter = slice_opt_leading_rows(&b.per_layer_inter, m, cap)?;

        let mut ngram = HashMap::with_capacity(self.ngram.len());
        for (&k, cur) in &self.ngram {
            let (heads, _, _, _) = k;
            let mut dst = cur.clone();
            if let Some(src) = b.ngram.get(&k) {
                dst.rows_2d = slice_leading_rows(&src.rows_2d, m, cap)?;
                dst.rows_1d = slice_leading_rows(&src.rows_1d, m * heads, cap * heads)?;
                dst.gathered_2d = slice_leading_rows(&src.gathered_2d, m * heads, cap * heads)?;
                dst.gathered_3d = slice_leading_rows(&src.gathered_3d, m, cap)?;
                dst.key_3d = slice_leading_rows(&src.key_3d, m, cap)?;
                dst.key_s_3d = slice_leading_rows(&src.key_s_3d, m, cap)?;
                dst.value_3d = slice_leading_rows(&src.value_3d, m, cap)?;
                dst.value_2d = slice_leading_rows(&src.value_2d, m, cap)?;
                dst.scales = slice_opt_leading_rows(&src.scales, m, cap)?;
            }
            ngram.insert(k, dst);
        }

        let streams = match (&b.streams, &self.streams) {
            (Some(src), Some(cur)) => {
                let mut dst = cur.clone();
                dst.streams_a_2d = slice_leading_rows(&src.streams_a_2d, m, cap)?;
                dst.streams_a_3d = slice_leading_rows(&src.streams_a_3d, m, cap)?;
                dst.streams_b_3d = slice_leading_rows(&src.streams_b_3d, m, cap)?;
                dst.mix = match &src.mix {
                    StreamMixScratch::LowRank { low, inverse } => StreamMixScratch::LowRank {
                        low: slice_opt_leading_rows(low, m, cap)?,
                        inverse: slice_opt_leading_rows(inverse, m, cap)?,
                    },
                    StreamMixScratch::Sinkhorn { comb, carried } => StreamMixScratch::Sinkhorn {
                        comb: slice_leading_rows(comb, m, cap)?,
                        carried: match carried {
                            Some(views) => Some(CarriedStreams {
                                initial: slice_leading_rows(&views.initial, m, cap)?,
                                a: slice_leading_rows(&views.a, m, cap)?,
                                b: slice_leading_rows(&views.b, m, cap)?,
                            }),
                            None => None,
                        },
                    },
                };
                dst.inject = slice_leading_rows(&src.inject, m, cap)?;
                dst.mixer_proj_f32 = slice_leading_rows(&src.mixer_proj_f32, m, cap)?;
                dst.mixer_proj_3d = slice_leading_rows(&src.mixer_proj_3d, m, cap)?;
                Some(dst)
            }
            _ => self.streams.clone(),
        };

        let tokens = slice_leading_rows(&b.tokens, m, cap)?;
        let embedding_tokens = slice_opt_leading_rows(&b.embedding_tokens, m, cap)?;
        let coordinates = slice_leading_rows(&b.coordinates, m, cap)?;
        let media_mask = slice_opt_leading_rows(&b.media_mask, m, cap)?;
        let identity_rows = slice_leading_rows(&b.identity_rows, m, cap)?;

        let mut history_domains = Vec::with_capacity(self.history_domains.len());
        for dom in &self.history_domains {
            let visible = slice_leading_rows(&dom.visible_cap, m, cap)?;
            let fresh = slice_leading_rows(&dom.fresh_cap, m, cap)?;
            let destinations = slice_leading_rows(&dom.destinations_cap, m, cap)?;
            let complete = slice_leading_rows(&dom.complete_cap, m, cap)?;
            let unit_ranges = slice_leading_rows(&dom.unit_ranges_cap, m, cap)?;
            let (visible_tiles, complete_tiles) =
                build_history_domain_tiles(&visible, &complete, &picked, m)?;
            history_domains.push(StagedHistoryDomainViews {
                visible,
                fresh,
                destinations,
                complete,
                unit_ranges,
                visible_tiles,
                complete_tiles,
            });
        }

        Ok(StagedActiveViews {
            views: StepScratchCapacityBacking {
                embedded,
                hidden_a,
                hidden_b,
                hidden_a_3d,
                hidden_b_3d,
                tail_proj_f32,
                tail_proj_3d,
                short_conv,
                attention,
                attention_selection,
                picked,
                gated_delta,
                state_space,
                dense_inter,
                routed,
                parallel_dense_out,
                parallel_routed_out,
                zero_hidden,
                zero_hidden_3d,
                per_layer_gathered,
                per_layer_proj_3d,
                per_layer_proj_mlp,
                per_layer_rows,
                per_layer_inter,
                ngram,
                streams,
                block_attention,
                tokens,
                embedding_tokens,
                coordinates,
                media_mask,
                identity_rows,
            },
            history_domains,
        })
    }

    /// Infallibly commit pre-staged active views into `self`.
    fn commit_active_views(&mut self, staged: StagedActiveViews<T>) {
        let StagedActiveViews {
            views,
            history_domains,
        } = staged;
        assert_eq!(
            history_domains.len(),
            self.history_domains.len(),
            "staged history domain count must match self.history_domains"
        );
        self.embedded = views.embedded;
        self.hidden_a = views.hidden_a;
        self.hidden_b = views.hidden_b;
        self.hidden_a_3d = views.hidden_a_3d;
        self.hidden_b_3d = views.hidden_b_3d;
        self.tail_proj_f32 = views.tail_proj_f32;
        self.tail_proj_3d = views.tail_proj_3d;
        self.short_conv = views.short_conv;
        self.attention = views.attention;
        self.attention_selection = views.attention_selection;
        self.picked = views.picked;
        self.gated_delta = views.gated_delta;
        self.state_space = views.state_space;
        self.dense_inter = views.dense_inter;
        self.routed = views.routed;
        self.parallel_dense_out = views.parallel_dense_out;
        self.parallel_routed_out = views.parallel_routed_out;
        self.zero_hidden = views.zero_hidden;
        self.zero_hidden_3d = views.zero_hidden_3d;
        self.per_layer_gathered = views.per_layer_gathered;
        self.per_layer_proj_3d = views.per_layer_proj_3d;
        self.per_layer_proj_mlp = views.per_layer_proj_mlp;
        self.per_layer_rows = views.per_layer_rows;
        self.per_layer_inter = views.per_layer_inter;
        self.ngram = views.ngram;
        self.streams = views.streams;
        self.block_attention = views.block_attention;
        self.tokens = views.tokens;
        self.embedding_tokens = views.embedding_tokens;
        self.coordinates = views.coordinates;
        self.media_mask = views.media_mask;
        self.identity_rows = views.identity_rows;
        for (dom, next) in self.history_domains.iter_mut().zip(history_domains) {
            dom.visible = next.visible;
            dom.fresh = next.fresh;
            dom.destinations = next.destinations;
            dom.complete = next.complete;
            dom.unit_ranges = next.unit_ranges;
            dom.visible_tiles = next.visible_tiles;
            dom.complete_tiles = next.complete_tiles;
        }
    }

    fn slice_views(&mut self, active_rows: usize) -> Result<(), String>
    where
        T: ActiveView,
    {
        if active_rows == 0 || active_rows > self.capacity_rows {
            return Err(format!(
                "invalid active_rows {active_rows} for scratch capacity {}: must be in 1..={}",
                self.capacity_rows, self.capacity_rows
            ));
        }
        if self.rows == active_rows {
            return Ok(());
        }
        self.ensure_capacity_backing();
        let staged = self.stage_active_views(active_rows)?;
        self.commit_active_views(staged);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
impl StepScratchBuffers {
    pub(crate) fn allocate(
        charges: &Charges,
        decoder: &Decoder,
        plan: &TargetProgramPlan,
        row_class: RowClass,
    ) -> Result<Self, crate::SubmitError> {
        Self::allocate_with_elided(
            charges,
            decoder,
            plan,
            row_class,
            &ElidedScratchSet::default(),
            false,
        )
    }

    pub(crate) fn allocate_with_elided(
        charges: &Charges,
        decoder: &Decoder,
        plan: &TargetProgramPlan,
        row_class: RowClass,
        elided: &ElidedScratchSet,
        has_indirect_embedding: bool,
    ) -> Result<Self, crate::SubmitError> {
        let layout = storage::Tracked::new(charges);
        let mut buffers = storage::scratch(
            &layout, decoder, plan, row_class, elided, has_indirect_embedding,
            storage::ReadoutSlots::INITIAL,
        )?;
        buffers.initial_storage = layout.into_storage();
        Ok(buffers)
    }

    /// Resolved `[M] u32` token IDs uploaded by the most recent
    /// [`Self::upload_step_view`] (`u32::MAX` for absent/padding rows).
    #[inline]
    pub(crate) fn uploaded_tokens(&self) -> &[u32] {
        &self.staging.tokens
    }

    /// Resolved `[M] i32` media mask uploaded by [`Self::upload_media_mask`],
    /// present whenever this plan consumes a media mask (`1` on media rows).
    #[inline]
    pub(crate) fn uploaded_media_mask(&self) -> Option<&[i32]> {
        self.media_mask
            .is_some()
            .then_some(self.staging.media_mask.as_slice())
    }

    /// Populate and upload `[M] i32` media mask from `source` whenever this
    /// plan has a media mask (`Router::media_bias` or `NGramMedia::Blocking`).
    pub(super) fn upload_media_mask(
        &mut self,
        source: super::StepSource<'_>,
    ) -> Result<(), StorageFailure> {
        let Some(media_mask) = &mut self.media_mask else {
            return Ok(());
        };
        let rows = self.rows;
        self.staging.media_mask.clear();
        self.staging.media_mask.resize(rows, 0);
        source.fill_media_mask(&mut self.staging.media_mask);
        self.staging.bytes.clear();
        self.staging.bytes.reserve(rows * 4);
        for &v in &self.staging.media_mask {
            self.staging.bytes.extend_from_slice(&v.to_le_bytes());
        }
        media_mask
            .write_from_host(&self.staging.bytes)
            .map_err(|e| StorageFailure::from(e).context("upload media_mask"))?;
        Ok(())
    }

    /// Bind the live views after active-row slicing. Both mesh uploads and
    /// resident vision features use the same conditioning kernels.
    pub(super) fn bind_conditioning(
        &mut self,
        entry: &compiled_ops::EntryStageNodes,
        source: super::StepSource<'_>,
    ) -> Result<(), StorageFailure> {
        use super::StepSource;

        self.conditioning.clear();
        if entry.conditioning.is_empty() {
            return Ok(());
        }
        let residual = if entry.conditioning_follows_norm() { &self.hidden_b } else { &self.hidden_a };
        let mut bind = |start: usize, input: Tensor| -> Result<(), String> {
            let start = start as u64;
            let out = residual.slice_leading(start, start + input.extents()[0])
                .map_err(|e| format!("conditioning destination: {e}"))?;
            self.conditioning.push((input, out));
            Ok(())
        };
        match source {
            StepSource::Rank(inputs) => {
                for span in inputs.overlays.slices() {
                    let shape = [span.rows.len() as u64, residual.extents()[1]];
                    let tensor = Tensor::from_host(&self.charges, Element::f32(), &shape, &span.bytes)
                        .map_err(|e| StorageFailure::from(e).allocating("conditioning slice"))?;
                    bind(span.rows.start, tensor)?;
                }
            }
            StepSource::Batch(core) => {
                let TargetTokens::Host(slots) = core.tokens() else {
                    unreachable!("only host slots carry conditioning")
                };
                for (batch, slot) in core.batch().slots().zip(slots) {
                    let base = batch.span().start;
                    if let Some(lease) = &slot.conditioning {
                        let allocation = lease.allocation();
                        let tensor = allocation.tensor().map_err(|e| e.to_string())?;
                        for range in allocation.ranges() {
                            let rows = &range.destination;
                            let input = tensor.slice_leading(rows.start as u64, rows.end as u64)
                                .map_err(|e| format!("slice conditioning input: {e}"))?;
                            bind(base + rows.start, input)?;
                        }
                    }
                    for slice in &slot.conditioning_slices {
                        let span = &slice.source;
                        let input = span.features.allocation()
                            .slice(span.start..span.start + span.count)
                            .map_err(|e| format!("slice vision features: {e}"))?;
                        bind(base + slice.destination, input)?;
                    }
                }
            }
            StepSource::Direct => unreachable!("unconditioned step has no overlay nodes"),
        }
        assert_eq!(self.conditioning.len(), entry.conditioning.len());
        Ok(())
    }

    /// Live `[M] i32` input tokens device buffer.
    #[inline]
    pub(crate) fn tokens_tensor(&self) -> &Tensor {
        &self.tokens
    }

    /// Live `[M, 4] i32` input coordinates device buffer.
    #[inline]
    pub(crate) fn coordinates_tensor(&self) -> &Tensor {
        &self.coordinates
    }

    /// Re-slice all `M`-dimensioned scratch and metadata views to `active_rows`
    /// (`1..=self.capacity_rows`) transactionally with zero device allocations.
    /// Fails closed if `active_rows == 0`, `active_rows > self.capacity_rows`,
    /// any view slice fails, or `identity_rows` certification fails.
    ///
    /// All sliced views are staged into a temporary [`StagedActiveViews`] and
    /// `identity_rows` is certified BEFORE recording the host shadow or mutating
    /// any view field or `self.rows`. On any failure, every view, host shadow,
    /// `self.router_probes`, and `self.rows` remains completely unchanged.
    ///
    /// On `Decode` and capacity-stable CUDA Graph steps (`active_rows == self.rows`),
    /// this is an O(1) integer comparison with zero clones or view work.
    pub(crate) fn set_active_rows(&mut self, active_rows: usize) -> Result<(), String> {
        self.set_active_rows_with_hooks(
            active_rows,
            |identity_rows, vals, bound| {
                seismic::kernel::certify_host_indices_u32(identity_rows, vals, bound, None)
                    .map(|_| ())
                    .map_err(|e| format!("certify identity_rows against {bound}: {e}"))
            },
            seismic::kernel::record_host_tensor_shadow,
        )
    }

    pub(super) fn set_active_rows_with_hooks(
        &mut self,
        active_rows: usize,
        certify: impl FnOnce(&Tensor, &[u32], u64) -> Result<(), String>,
        record_shadow: impl FnOnce(&Tensor, &[u8]),
    ) -> Result<(), String> {
        if active_rows == 0 || active_rows > self.capacity_rows {
            return Err(format!(
                "invalid active_rows {active_rows} for scratch capacity {}: must be in 1..={}",
                self.capacity_rows, self.capacity_rows
            ));
        }
        if active_rows == self.rows {
            return Ok(());
        }
        self.ensure_capacity_backing();
        // Phase 1 (fallible, &self immutable): stage all sliced views into a
        // temporary value so any late slice failure leaves `self` untouched.
        let staged = self.stage_active_views(active_rows)?;
        let target = active_rows;
        let m = target as u64;
        // Phase 2 (fallible): certify the staged `identity_rows` view BEFORE
        // recording its host shadow or committing any field on `self`.
        self.staging.u32_a.clear();
        self.staging.u32_a.extend(0..target as u32);
        certify(&staged.views.identity_rows, &self.staging.u32_a, m)?;
        // Phase 3 (infallible commit): record host shadow, swap staged views
        // into `self`, clear router probes, and advance `self.rows`.
        let id_bytes = stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_a);
        record_shadow(&staged.views.identity_rows, id_bytes);
        self.commit_active_views(staged);
        self.router_probes.clear();
        self.rows = target;
        Ok(())
    }

    /// Test-only helper to replace the late `coordinates` capacity backing view
    /// with a 1-row slice so transactional rollback tests can inject a real
    /// `slice_leading` failure *after* earlier views (`embedded`, `hidden_a`,
    /// `hidden_b`, `tokens`) have already been sliced.
    #[cfg(test)]
    pub(super) fn swap_backing_coordinates_for_test(&mut self, replacement: Tensor) -> Tensor {
        self.ensure_capacity_backing();
        std::mem::replace(
            &mut self.backing.as_mut().expect("backing initialized").coordinates,
            replacement,
        )
    }

    /// Upload sampled host token rows into `tr_buf` reusing `self.staging.bytes`
    /// with zero steady-state heap allocation.
    pub(crate) fn upload_token_rows(
        &mut self,
        tr_buf: &Tensor,
        host_tokens: &[i32],
        dispatch_rows: usize,
    ) -> Result<(), StorageFailure> {
        self.staging.bytes.clear();
        self.staging.bytes.reserve(dispatch_rows.saturating_mul(4));
        for r in 0..dispatch_rows {
            let tok = host_tokens.get(r).copied().unwrap_or(-1);
            self.staging.bytes.extend_from_slice(&tok.to_le_bytes());
        }
        tr_buf
            .clone()
            .write_from_host(&self.staging.bytes)
            .map_err(|e| StorageFailure::from(e).context("upload host token_rows"))?;
        seismic::kernel::record_host_tensor_shadow(tr_buf, &self.staging.bytes);
        Ok(())
    }

    /// Upload per-step metadata from a borrowed [`StepUploadView`] into
    /// reusable device buffers (reusing existing device allocations via
    /// `write_from_host` and reusing host staging buffers with zero steady-state
    /// heap allocations).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_step_view(
        &mut self,
        charges: &Charges,
        decoder: &Decoder,
        _plan: &TargetProgramPlan,
        weights: &TargetWeights,
        per_layer: Option<&crate::resident_weights::ResidentPerLayer>,
        masks: &[Arc<[u32]>],
        has_stored_tables: bool,
        input: &StepUploadView<'_>,
        selection: AdmittedSelectionPlan,
        dispatch_mode: RowDispatchMode,
    ) -> Result<Option<GraphOutputTensor>, StorageFailure> {
        let dispatch_rows = resolve_dispatch_rows(
            input.plan_key.row_class,
            input.actual_rows,
            dispatch_mode,
        )?;
        self.set_active_rows(dispatch_rows)?;
        let rows = self.rows;

        // 1. Tokens: `[M] i32` with `-1` for absent/padding rows.
        // For whole-resident `DeviceSelected` steps whose producer emitted a
        // device-resident `Option<Index<V>>` (`[M] i32`), bind that tensor
        // directly with zero host round-trip.
        let mut used_device_selected = false;
        let mut retained_selected_tokens: Option<GraphOutputTensor> = None;
        self.device_selected_tokens = None;
        match input.tokens {
            TokenInputView::Host(host_tokens) => {
                self.staging.tokens.clear();
                self.staging.tokens.resize(rows, u32::MAX);
                for (dst, &src) in self.staging.tokens.iter_mut().zip(host_tokens.iter()) {
                    *dst = if src >= 0 {
                        src as u32
                    } else if src == -1 {
                        u32::MAX
                    } else {
                        return Err(format!(
                            "invalid negative host token id {src} (only -1 is absent)"
                        ).into());
                    };
                }
            }
            TokenInputView::DeviceSelected { selected, guesses } => {
                if let Some(g) = guesses {
                    validate_speculative_guesses(g, self.capacity_rows)?;
                }
                if !weights.embedding_table.is_streamed()
                    && !has_stored_tables
                    && per_layer.is_none()
                {
                    if let Some(dev_toks) = selected.device_selection_tokens().filter(|t| {
                        t.extents() == [rows as u64]
                            || t.extents() == [self.capacity_rows as u64]
                    }) {
                        let view = if dev_toks.extents()[0] == rows as u64 {
                            dev_toks.clone()
                        } else {
                            dev_toks
                                .slice_leading(0, rows as u64)
                                .map_err(|e| format!("slice device_selected_tokens to {rows}: {e}"))?
                        };
                        self.device_selected_tokens = Some(view);
                        retained_selected_tokens = Some(selected.clone());
                        used_device_selected = true;
                    }
                }
                if !used_device_selected {
                    self.staging.tokens.clear();
                    self.staging.tokens.resize(rows, u32::MAX);
                    let bytes = selected
                        .read_selected_to_host()
                        .map_err(|e| format!("read device-selected tokens: {e}"))?;
                    for (dst, chunk) in self.staging.tokens.iter_mut().zip(bytes.chunks_exact(8)) {
                        let tok = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        let status = i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                        *dst = if status != 0 || tok == -1 {
                            u32::MAX
                        } else if tok >= 0 {
                            tok as u32
                        } else {
                            return Err(format!(
                                "invalid negative device-selected token id {tok} (only -1 is absent)"
                            ).into());
                        };
                    }
                }
            }
        }
        if !used_device_selected {
            let tok_bytes = stage_u32_bytes(&mut self.staging.bytes, &self.staging.tokens);
            self.tokens
                .write_from_host(tok_bytes)
                .map_err(|e| StorageFailure::from(e).context("upload tokens"))?;
            seismic::kernel::record_host_tensor_shadow(&self.tokens, tok_bytes);
            seismic::kernel::certify_host_indices_u32(
                &self.tokens,
                &self.staging.tokens,
                decoder.vocabulary,
                Some(u64::from(u32::MAX)),
            )
            .map_err(|e| {
                format!(
                    "certify logical tokens against vocabulary {}: {e}",
                    decoder.vocabulary
                )
            })?;
        }

        // 1b. Streamed embedding slot indices: when `embedding_table` is
        // streamed (`DeviceTable`), logical tokens have already been validated
        // against `decoder.vocabulary` above before touching the cache. Bring
        // any absent rows into device slots and upload their physical slot
        // indices in `0..table_rows` for `embedding_rows`, while keeping
        // `self.tokens` as logical token IDs for `ngram_rows` and stored-table
        // lookups.
        if let Some(emb_tokens) = &mut self.embedding_tokens {
            let table_rows = weights.embedding.values.extents().first().copied().unwrap_or(0);
            self.staging.embedding_i32.clear();
            self.staging.embedding_i32.reserve(self.staging.tokens.len());
            for &tok in &self.staging.tokens {
                let row = if tok == u32::MAX {
                    -1
                } else {
                    i32::try_from(tok)
                        .map_err(|_| format!("embedding token {tok} exceeds i32::MAX"))?
                };
                self.staging.embedding_i32.push(row);
            }
            let slots = weights
                .embedding_table
                .resolve_slots(&self.staging.embedding_i32)
                .map_err(|e| format!("resolve streamed embedding slots: {e}"))?;
            self.staging.embedding_tokens.clear();
            self.staging.embedding_tokens.reserve(slots.len());
            for slot in slots {
                let encoded = if slot >= 0 {
                    slot as u32
                } else if slot == -1 {
                    u32::MAX
                } else {
                    return Err(format!(
                        "invalid negative streamed embedding slot {slot} (only -1 is absent)"
                    ).into());
                };
                self.staging.embedding_tokens.push(encoded);
            }
            let emb_bytes =
                stage_u32_bytes(&mut self.staging.bytes, &self.staging.embedding_tokens);
            emb_tokens
                .write_from_host(emb_bytes)
                .map_err(|e| StorageFailure::from(e).context("upload embedding_tokens"))?;
            seismic::kernel::record_host_tensor_shadow(emb_tokens, emb_bytes);
            seismic::kernel::certify_host_indices_u32(
                emb_tokens,
                &self.staging.embedding_tokens,
                table_rows,
                Some(u64::from(u32::MAX)),
            )
            .map_err(|e| {
                format!("certify streamed embedding slots against {table_rows}: {e}")
            })?;
        }

        // 1c. Per-layer entry (PLE) table gather: when `per_layer` is present,
        // gather each batch row's token embedding from `StreamedTable` directly
        // into `self.per_layer_gathered`.
        if let (Some(ple), Some(gathered_buf)) = (per_layer, self.per_layer_gathered.as_mut()) {
            let row_ids: Vec<i64> = self
                .staging
                .tokens
                .iter()
                .map(|&tok| if tok == u32::MAX { 0i64 } else { i64::from(tok) })
                .collect();
            ple.table
                .gather(&row_ids, |bytes| gathered_buf.write_from_host(bytes))
                .map_err(|e| format!("gather per_layer table: {e}"))?
                .map_err(|e| StorageFailure::from(e).context("upload per_layer gathered rows"))?;
        }

        // 2. Coordinates: `[M, 4] i32` (written directly into reusable byte buffer).
        self.staging.bytes.clear();
        self.staging.bytes.reserve(rows * 16);
        let copied = input.positions.len().min(rows);
        for pos in &input.positions[..copied] {
            for &coord in pos {
                self.staging.bytes.extend_from_slice(&coord.to_le_bytes());
            }
        }
        if copied < rows {
            self.staging.bytes.resize(rows * 16, 0);
        }
        self.coordinates
            .write_from_host(&self.staging.bytes)
            .map_err(|e| StorageFailure::from(e).context("upload coordinates"))?;

        let demand = input.plan_key.demand();
        let has_readout = demand.computes_features()
            || demand.computes_logits()
            || demand.contains(Demand::SELECT);

        if has_readout {
            // 3. Readout `out_rows`: `[O] u32` (already validated by `selection`).
            self.staging.u32_a.clear();
            if input.out_rows.is_empty() {
                self.staging.u32_a.push(0u32);
            } else {
                self.staging.u32_a.reserve(input.out_rows.len());
                for &r in input.out_rows {
                    self.staging.u32_a.push(r as u32);
                }
            }
            let out_rows_count = self.staging.u32_a.len();
            let out_rows_bytes = stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_a);
            if out_rows_count != self.out_rows_len {
                self.out_rows = Metadata::Rows.write(charges, out_rows_count, out_rows_bytes)
                .map_err(|e| StorageFailure::from(e).allocating("out_rows"))?;
                self.out_rows_len = out_rows_count;
            } else {
                self.out_rows
                    .write_from_host(out_rows_bytes)
                    .map_err(|e| StorageFailure::from(e).context("upload out_rows"))?;
            }
            seismic::kernel::record_host_tensor_shadow(&self.out_rows, out_rows_bytes);
            seismic::kernel::certify_host_indices_u32(
                &self.out_rows,
                &self.staging.u32_a,
                rows as u64,
                None,
            )
            .map_err(|e| format!("certify out_rows against {rows}: {e}"))?;

            if demand.computes_features() {
                let effective_feature_rows = if input.feature_rows.is_empty() {
                    input.out_rows
                } else {
                    input.feature_rows
                };
                self.staging.u32_a.clear();
                if effective_feature_rows.is_empty() {
                    self.staging.u32_a.push(0u32);
                } else {
                    self.staging.u32_a.reserve(effective_feature_rows.len());
                    for &r in effective_feature_rows {
                        self.staging.u32_a.push(r as u32);
                    }
                }
                let feature_rows_count = self.staging.u32_a.len();
                let feature_rows_bytes =
                    stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_a);
                if self.feature_rows.is_none() || feature_rows_count != self.feature_rows_len {
                    self.feature_rows = Some(
                        Metadata::Rows
                            .write(charges, feature_rows_count, feature_rows_bytes)
                            .map_err(|e| StorageFailure::from(e).allocating("feature_rows"))?,
                    );
                    self.feature_rows_len = feature_rows_count;
                } else if let Some(buf) = self.feature_rows.as_mut() {
                    buf.write_from_host(feature_rows_bytes)
                        .map_err(|e| StorageFailure::from(e).context("upload feature_rows"))?;
                }
                if let Some(buf) = self.feature_rows.as_ref() {
                    seismic::kernel::record_host_tensor_shadow(buf, feature_rows_bytes);
                    seismic::kernel::certify_host_indices_u32(
                        buf,
                        &self.staging.u32_a,
                        rows as u64,
                        None,
                    )
                    .map_err(|e| format!("certify feature_rows against {rows}: {e}"))?;
                }
            }

            // 4. Selection uploads driven strictly by the admitted `selection.mode`.
            if selection.mode.samples() {
                let sx = selection.select_rows_count;
                self.staging.bytes.clear();
                self.staging.bytes.reserve(sx * 6 * 4);
                let copied_draws = input.draws.len().min(sx);
                for draw in &input.draws[..copied_draws] {
                    for &word in draw {
                        self.staging.bytes.extend_from_slice(&word.to_le_bytes());
                    }
                }
                if copied_draws < sx {
                    self.staging.bytes.resize(sx * 6 * 4, 0);
                }
                if sx != self.draws_len {
                    self.draws = Metadata::Draws.write(charges, sx, &self.staging.bytes)
                    .map_err(|e| StorageFailure::from(e).allocating("draws"))?;
                    self.draws_len = sx;
                } else {
                    self.draws
                        .write_from_host(&self.staging.bytes)
                        .map_err(|e| StorageFailure::from(e).context("upload draws"))?;
                }

                if selection.has_mask {
                    let mask_words = (decoder.vocabulary as usize).div_ceil(32);
                    self.staging.u32_a.clear();
                    self.staging.u32_a.reserve(sx * mask_words);
                    for i in 0..sx {
                        let mask_idx = input.mask_rows.get(i).copied().unwrap_or(-1);
                        if mask_idx >= 0 {
                            let words = &masks[mask_idx as usize][..mask_words];
                            self.staging.u32_a.extend_from_slice(words);
                        } else {
                            self.staging
                                .u32_a
                                .resize(self.staging.u32_a.len() + mask_words, u32::MAX);
                        }
                    }
                    let mask_bytes = stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_a);
                    if self.mask.is_none()
                        || self.mask_rows_cap != sx
                        || self.mask_words_cap != mask_words
                    {
                        self.mask = Some(
                            Metadata::Mask(mask_words as u64).write(charges, sx, mask_bytes)
                            .map_err(|e| StorageFailure::from(e).allocating("sampling mask"))?,
                        );
                        self.mask_rows_cap = sx;
                        self.mask_words_cap = mask_words;
                    } else if let Some(ref mut buf) = self.mask {
                        buf.write_from_host(mask_bytes)
                            .map_err(|e| StorageFailure::from(e).context("upload sampling mask"))?;
                    }
                }

                if selection.mode.uses_certified_head() {
                    self.staging.bytes.clear();
                    self.staging.bytes.reserve(sx * 4);
                    for i in 0..sx {
                        let temp = input
                            .shaping
                            .get(i)
                            .map_or(1.0f32, |s| if s[0] > 0.0 { s[0] } else { 1.0 });
                        self.staging.bytes.extend_from_slice(&temp.to_le_bytes());
                    }
                    if sx != self.temperature_len {
                        self.temperature = Metadata::Temperature.write(charges, sx, &self.staging.bytes)
                        .map_err(|e| StorageFailure::from(e).allocating("temperature"))?;
                        self.temperature_len = sx;
                    } else {
                        self.temperature
                            .write_from_host(&self.staging.bytes)
                            .map_err(|e| StorageFailure::from(e).context("upload temperature"))?;
                    }

                    let need_alloc = self
                        .progressive
                        .as_ref()
                        .is_none_or(|p| p.rows != out_rows_count);
                    if need_alloc {
                        self.progressive = Some(ProgressiveReadoutScratch::allocate(
                            charges,
                            decoder,
                            out_rows_count,
                        )?);
                    }
                }

                if selection.mode.uses_shape_rows() {
                    // Upload `select_rows: [SX] Index<O>` (u32, certified against `out_rows_count`).
                    self.staging.u32_a.clear();
                    self.staging.u32_a.reserve(sx);
                    if selection.has_select_subset {
                        for &sel_row in input.select_rows.iter().take(sx) {
                            self.staging.u32_a.push(sel_row as u32);
                        }
                    } else {
                        for i in 0..sx {
                            self.staging.u32_a.push(i as u32);
                        }
                    }
                    let sel_bytes = stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_a);
                    if self.select_rows.is_none() || self.select_rows_len != sx {
                        self.select_rows = Some(
                            Metadata::SelectRows.write(charges, sx, sel_bytes)
                                .map_err(|e| StorageFailure::from(e).allocating("select_rows"))?,
                        );
                        self.select_rows_len = sx;
                    } else if let Some(ref mut buf) = self.select_rows {
                        buf.write_from_host(sel_bytes)
                            .map_err(|e| StorageFailure::from(e).context("upload select_rows"))?;
                    }
                    if let Some(ref buf) = self.select_rows {
                        seismic::kernel::record_host_tensor_shadow(buf, sel_bytes);
                        seismic::kernel::certify_host_indices_u32(
                            buf,
                            &self.staging.u32_a,
                            out_rows_count as u64,
                            None,
                        )
                        .map_err(|e| {
                            format!("certify select_rows against {out_rows_count}: {e}")
                        })?;
                    }

                    // Upload `params: [SX, 8] f32`.
                    self.staging.bytes.clear();
                    self.staging.bytes.reserve(sx * SHAPING_WIDTH * 4);
                    for i in 0..sx {
                        let params = input.shaping.get(i).copied().unwrap_or(IDENTITY_SHAPING);
                        for v in params {
                            self.staging.bytes.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    if self.shaping_params.is_none() || sx != self.shaping_params_len {
                        self.shaping_params = Some(
                            Metadata::ShapingParameters.write(charges, sx, &self.staging.bytes)
                            .map_err(|e| StorageFailure::from(e).allocating("shaping params"))?,
                        );
                        self.shaping_params_len = sx;
                    } else if let Some(ref mut buf) = self.shaping_params {
                        buf.write_from_host(&self.staging.bytes)
                            .map_err(|e| StorageFailure::from(e).context("upload shaping params"))?;
                    }

                    // Upload `history: [SX, HISTORY_WIDTH] Option<Index<V>>` (u32, u32::MAX = None).
                    self.staging.u32_a.clear();
                    self.staging.u32_a.reserve(sx * HISTORY_WIDTH);
                    for i in 0..sx {
                        if let Some(row_hist) = input.history.get(i) {
                            for &tok in row_hist {
                                if tok >= 0 {
                                    self.staging.u32_a.push(tok as u32);
                                } else if tok == -1 {
                                    self.staging.u32_a.push(u32::MAX);
                                } else {
                                    return Err(format!(
                                        "invalid negative shaping history token id {tok} at row {i} (only -1 is absent)"
                                    ).into());
                                }
                            }
                        } else {
                            self.staging
                                .u32_a
                                .resize(self.staging.u32_a.len() + HISTORY_WIDTH, u32::MAX);
                        }
                    }
                    let hist_bytes = stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_a);
                    if self.shaping_history.is_none() || sx != self.shaping_history_len {
                        self.shaping_history = Some(
                            Metadata::ShapingHistory.write(charges, sx, hist_bytes)
                            .map_err(|e| StorageFailure::from(e).allocating("shaping history"))?,
                        );
                        self.shaping_history_len = sx;
                    } else if let Some(ref mut buf) = self.shaping_history {
                        buf.write_from_host(hist_bytes)
                            .map_err(|e| StorageFailure::from(e).context("upload shaping history"))?;
                    }
                    if let Some(ref buf) = self.shaping_history {
                        seismic::kernel::record_host_tensor_shadow(buf, hist_bytes);
                        seismic::kernel::certify_host_indices_u32(
                            buf,
                            &self.staging.u32_a,
                            decoder.vocabulary,
                            Some(u64::from(u32::MAX)),
                        )
                        .map_err(|e| {
                            format!(
                                "certify shaping history against vocabulary {}: {e}",
                                decoder.vocabulary
                            )
                        })?;
                    }
                }

                if selection.mode.uses_separate_selection_logits()
                    && (self.selection_logits.is_none() || self.selection_logits_rows != sx)
                {
                    self.selection_logits = Some(
                        Metadata::SelectionLogits(decoder.vocabulary).declare(charges, sx)
                            .map_err(|e| StorageFailure::from(e).allocating("selection logits"))?,
                    );
                    self.selection_logits_rows = sx;
                }
            }
        }

        // 5. History domain tables: `visible: [M, R] Range<T>` (u64), `fresh: [M] Range<M>` (u64), `destinations: [M] Option<Index<T>>` (i32).
        let cap_rows = self.capacity_rows as u64;
        let active_m = rows as u64;
        let segs_cap = input.row_class.segments().max(1);
        let dom_count = input.history_domains.len();
        while self.history_domains.len() < dom_count {
            let storage::HistoryBacking {
                visible: visible_cap, fresh: fresh_cap, destinations: destinations_cap,
                complete: complete_cap, unit_ranges: unit_ranges_cap,
            } = storage::history(charges, cap_rows, segs_cap)?;
            let visible = slice_leading_rows(&visible_cap, active_m, cap_rows)?;
            let fresh = slice_leading_rows(&fresh_cap, active_m, cap_rows)?;
            let destinations = slice_leading_rows(&destinations_cap, active_m, cap_rows)?;
            let complete = slice_leading_rows(&complete_cap, active_m, cap_rows)?;
            let unit_ranges = slice_leading_rows(&unit_ranges_cap, active_m, cap_rows)?;
            let mut dom = DomainUploadScratch {
                visible_cap,
                visible,
                visible_segments: segs_cap,
                fresh_cap,
                fresh,
                destinations_cap,
                destinations,
                complete_cap,
                complete,
                unit_ranges_cap,
                unit_ranges,
                visible_tiles: HashMap::new(),
                complete_tiles: HashMap::new(),
            };
            refresh_history_domain_tiles(&mut dom, &self.picked, active_m)?;
            self.history_domains.push(dom);
        }

        for dom_idx in 0..dom_count {
            let upload_buf = &mut self.history_domains[dom_idx];
            let max_r = input.history_domains.visit_rows(dom_idx, rows, segs_cap, |_, _, _| {})?;
            if max_r != upload_buf.visible_segments {
                upload_buf.visible_cap =
                    storage::visible(charges, cap_rows, max_r)
                        .map_err(|e| e.allocating("visible"))?;
                upload_buf.visible =
                    slice_leading_rows(&upload_buf.visible_cap, active_m, cap_rows)?;
                upload_buf.visible_segments = max_r;
                refresh_history_domain_tiles(upload_buf, &self.picked, active_m)?;
            }

            self.staging.u64_a.clear();
            self.staging.u64_a.resize(rows * max_r, 0u64);
            self.staging.u32_a.clear();
            self.staging.u32_a.resize(rows, 0u32);
            self.staging.u64_b.clear();
            self.staging.u64_b.resize(rows, 0u64);

            for r in 0..rows {
                let mut total_vis = 0u32;
                for (j, &[start, end]) in input.history_domains.visible(dom_idx, r)?.iter().enumerate() {
                    // geometry validated all intervals and the complete sum.
                    self.staging.u64_a[r * max_r + j] = pack_range_u64(start as u32, end as u32);
                    total_vis += (end - start) as u32;
                }
                self.staging.u32_a[r] = total_vis;
                self.staging.u64_b[r] = pack_range_u64(0, total_vis);
            }

            let vis_bytes = stage_u64_bytes(&mut self.staging.bytes, &self.staging.u64_a);
            upload_buf
                .visible
                .write_from_host(vis_bytes)
                .map_err(|e| StorageFailure::from(e).context("upload visible"))?;
            seismic::kernel::record_host_tensor_shadow(&upload_buf.visible, vis_bytes);

            let complete_bytes = stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_a);
            upload_buf
                .complete
                .write_from_host(complete_bytes)
                .map_err(|e| StorageFailure::from(e).context("upload complete"))?;
            seismic::kernel::record_host_tensor_shadow(&upload_buf.complete, complete_bytes);

            let unit_ranges_bytes = stage_u64_bytes(&mut self.staging.bytes, &self.staging.u64_b);
            upload_buf
                .unit_ranges
                .write_from_host(unit_ranges_bytes)
                .map_err(|e| StorageFailure::from(e).context("upload unit_ranges"))?;
            seismic::kernel::record_host_tensor_shadow(&upload_buf.unit_ranges, unit_ranges_bytes);

            let fresh_slice = input.history_domains.fresh(dom_idx);
            self.staging.u64_a.clear();
            self.staging.u64_a.resize(rows, 0u64);
            for (r, &[s, e]) in fresh_slice.iter().take(rows).enumerate() {
                self.staging.u64_a[r] = pack_range_u64(s as u32, e as u32);
            }
            let fresh_bytes = stage_u64_bytes(&mut self.staging.bytes, &self.staging.u64_a);
            upload_buf
                .fresh
                .write_from_host(fresh_bytes)
                .map_err(|e| StorageFailure::from(e).context("upload fresh"))?;
            seismic::kernel::record_host_tensor_shadow(&upload_buf.fresh, fresh_bytes);
            seismic::kernel::certify_host_ranges_u64(
                &upload_buf.fresh,
                &self.staging.u64_a,
                rows as u64,
            )
            .map_err(|e| {
                format!("certify history domain {dom_idx} fresh ranges against {rows}: {e}")
            })?;

            let dst_slice: &[i32] = match input.history_domains {
                HistoryDomainsView::Batch(h) => h[dom_idx].destinations.as_slice(),
                HistoryDomainsView::Packed(d) => d[dom_idx].destinations.as_slice(),
            };
            self.staging.u32_a.clear();
            self.staging.u32_a.resize(rows, u32::MAX);
            for (r, &d) in dst_slice.iter().take(rows).enumerate() {
                self.staging.u32_a[r] = if d >= 0 { d as u32 } else { u32::MAX };
            }
            let dst_bytes = stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_a);
            upload_buf
                .destinations
                .write_from_host(dst_bytes)
                .map_err(|e| StorageFailure::from(e).context("upload destinations"))?;
            seismic::kernel::record_host_tensor_shadow(&upload_buf.destinations, dst_bytes);
        }

        // 6. Recurrent bank tables (when model uses ShortConv or GatedDelta).
        let slots = input.recurrent.slots();
        if slots == 0 {
            self.recurrent = None;
        } else {
            self.staging.u64_a.clear();
            self.staging.u32_a.clear();
            self.staging.u32_b.clear();
            self.staging.u32_c.clear();
            self.staging.u32_d.clear();
            self.staging.u64_a.reserve(slots);
            self.staging.u32_a.reserve(slots);
            self.staging.u32_b.reserve(slots);
            self.staging.u32_c.reserve(slots);
            self.staging.u32_d.reserve(slots);

            match input.recurrent {
                RecurrentUploadView::Batch {
                    actual_slots,
                    segments,
                    bank,
                    previous_tape,
                    following_bank,
                    stop,
                } => {
                    if segments.len() < actual_slots
                        || bank.len() < actual_slots
                        || previous_tape.len() < actual_slots
                        || following_bank.len() < actual_slots
                        || stop.len() < actual_slots
                    {
                        return Err(format!(
                            "recurrent batch tables shorter than actual_slots={actual_slots}: segments={}, bank={}, previous_tape={}, following_bank={}, stop={}",
                            segments.len(),
                            bank.len(),
                            previous_tape.len(),
                            following_bank.len(),
                            stop.len()
                        ).into());
                    }
                    for i in 0..actual_slots {
                        let [s, e] = segments[i];
                        if s < 0 || e < s {
                            return Err(format!(
                                "invalid recurrent segment [{s}, {e}] at slot {i}"
                            ).into());
                        }
                        if stop[i] < 0
                            || bank[i] < 0
                            || previous_tape[i] < 0
                            || following_bank[i] < 0
                        {
                            return Err(format!(
                                "invalid negative recurrent routing at slot {i}: stop={}, bank={}, previous_tape={}, following_bank={}",
                                stop[i], bank[i], previous_tape[i], following_bank[i]
                            ).into());
                        }
                        self.staging
                            .u64_a
                            .push(pack_range_u64(s as u32, e as u32));
                        self.staging.u32_a.push(stop[i] as u32);
                        self.staging.u32_b.push(bank[i] as u32);
                        self.staging.u32_c.push(previous_tape[i] as u32);
                        self.staging.u32_d.push(following_bank[i] as u32);
                    }
                }
                RecurrentUploadView::Packed {
                    slot_segments,
                    banks,
                } => {
                    if slot_segments.len() < banks.len() {
                        return Err(format!(
                            "recurrent slot_segments length {} is shorter than banks length {}",
                            slot_segments.len(),
                            banks.len()
                        ).into());
                    }
                    for (i, bank) in banks.iter().enumerate() {
                        let [s, e] = slot_segments[i];
                        if s < 0 || e < s {
                            return Err(format!(
                                "invalid recurrent segment [{s}, {e}] at slot {i}"
                            ).into());
                        }
                        if bank.stop < 0
                            || bank.bank < 0
                            || bank.previous_tape < 0
                            || bank.following_bank < 0
                        {
                            return Err(format!(
                                "invalid negative recurrent routing at slot {i}: stop={}, bank={}, previous_tape={}, following_bank={}",
                                bank.stop, bank.bank, bank.previous_tape, bank.following_bank
                            ).into());
                        }
                        self.staging
                            .u64_a
                            .push(pack_range_u64(s as u32, e as u32));
                        self.staging.u32_a.push(bank.stop as u32);
                        self.staging.u32_b.push(bank.bank as u32);
                        self.staging.u32_c.push(bank.previous_tape as u32);
                        self.staging.u32_d.push(bank.following_bank as u32);
                    }
                }
            }

            let need_alloc = self.recurrent.as_ref().is_none_or(|r| r.slots != slots);
            if need_alloc {
                self.recurrent = Some(storage::recurrent(charges, slots)?);
            }
            if let Some(rec) = &mut self.recurrent {
                let b = stage_u64_bytes(&mut self.staging.bytes, &self.staging.u64_a);
                rec.segments
                    .write_from_host(b)
                    .map_err(|e| StorageFailure::from(e).context("upload recurrent segments"))?;
                seismic::kernel::record_host_tensor_shadow(&rec.segments, b);

                let b = stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_a);
                rec.stop
                    .write_from_host(b)
                    .map_err(|e| StorageFailure::from(e).context("upload recurrent stop"))?;
                seismic::kernel::record_host_tensor_shadow(&rec.stop, b);

                let b = stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_b);
                rec.previous_bank
                    .write_from_host(b)
                    .map_err(|e| StorageFailure::from(e).context("upload recurrent prev_bank"))?;
                seismic::kernel::record_host_tensor_shadow(&rec.previous_bank, b);

                let b = stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_c);
                rec.previous_tape
                    .write_from_host(b)
                    .map_err(|e| StorageFailure::from(e).context("upload recurrent prev_tape"))?;
                seismic::kernel::record_host_tensor_shadow(&rec.previous_tape, b);

                let b = stage_u32_bytes(&mut self.staging.bytes, &self.staging.u32_d);
                rec.following_bank
                    .write_from_host(b)
                    .map_err(|e| StorageFailure::from(e).context("upload recurrent next_bank"))?;
                seismic::kernel::record_host_tensor_shadow(&rec.following_bank, b);
            }
            if let Some(rec) = &self.recurrent {
                seismic::kernel::certify_host_ranges_u64(
                    &rec.segments,
                    &self.staging.u64_a,
                    rows as u64,
                )
                .map_err(|e| format!("certify recurrent segments ranges against {rows}: {e}"))?;
                seismic::kernel::certify_host_segments_u64(
                    &rec.segments,
                    &self.staging.u64_a,
                    rows as u64,
                )
                .map_err(|e| format!("certify recurrent segments disjoint against {rows}: {e}"))?;
                seismic::kernel::certify_host_indices_u32(
                    &rec.stop,
                    &self.staging.u32_a,
                    (rows + 1) as u64,
                    None,
                )
                .map_err(|e| format!("certify recurrent stop against {}: {e}", rows + 1))?;
            }
        }

        Ok(retained_selected_tokens)
    }
}

// ---------------------------------------------------------------------------
// Bind-once executor templates (`BoundStepTemplate`)
// ---------------------------------------------------------------------------

/// Per-step dynamic tensor slot patched in O(1) when materializing a
/// [`BoundStepTemplate`] into [`StepNodeAction`]s.
///
/// Only tensors whose backing allocation can change between steps without
/// changing the `(RowClass, Demand)` topology or `StateStore` slab identity
/// appear here: leased per-step readout outputs and resizable scratch upload
/// buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DynamicTensorSlot {
    InputTokens,
    ConditioningInput(usize),
    ConditioningOutput(usize),
    OutputFeatures,
    OutputLogits,
    OutputSampledTokens,
    OutputSampledStatus,
    OutputRankMax,
    ProgressiveFeatures { reuse_output: bool },
    ProgressiveCoarse,
    ProgressiveFine,
    ProgressiveThresholdA,
    ProgressiveThresholdB,
    ProgressiveLength,
    ScratchOutRows,
    ScratchFeatureRows,
    ScratchSelectRows,
    ScratchDraws,
    ScratchTemperature,
    ScratchMask,
    ScratchSelectionLogits,
    ScratchShapingParams,
    ScratchShapingHistory,
    HistoryVisible(usize),
    HistoryVisibleSlice { domain: usize, start: u64, len: u64 },
    HistoryFresh(usize),
    HistoryDestinations(usize),
    HistoryComplete(usize),
    HistoryCompleteSlice { domain: usize, start: u64, len: u64 },
    HistoryUnitRanges(usize),
    RecurrentSegments,
    RecurrentStop,
    RecurrentPreviousBank,
    RecurrentPreviousTape,
    RecurrentFollowingBank,
}

impl DynamicTensorSlot {
    #[inline]
    fn resolve<'a, T, C>(
        self,
        scratch: &'a StepScratchBuffers<T, C>,
        outputs: Option<&'a StepOutputBuffers<T>>,
    ) -> Result<&'a T, StepGraphError> {
        let missing = |msg: &'static str| StepGraphError::DispatchFailed(msg.into());
        match self {
            Self::ConditioningInput(i) => Ok(&scratch.conditioning[i].0),
            Self::ConditioningOutput(i) => Ok(&scratch.conditioning[i].1),
            Self::InputTokens => Ok(scratch
                .device_selected_tokens
                .as_ref()
                .unwrap_or(&scratch.tokens)),
            Self::OutputFeatures => outputs
                .and_then(|o| o.features.as_ref())
                .ok_or_else(|| missing("readout features buffer missing")),
            Self::OutputLogits => outputs
                .and_then(|o| o.logits.as_ref())
                .ok_or_else(|| missing("readout logits buffer missing")),
            Self::OutputSampledTokens => outputs
                .and_then(|o| o.sampled_tokens.as_ref())
                .ok_or_else(|| missing("sample tokens buffer missing")),
            Self::OutputSampledStatus => outputs
                .and_then(|o| o.sampled_status.as_ref())
                .ok_or_else(|| missing("sample status buffer missing")),
            Self::OutputRankMax => outputs
                .and_then(|o| o.selected_packed.as_ref())
                .ok_or_else(|| missing("rank maximum buffer missing")),
            Self::ProgressiveFeatures { reuse_output } => {
                if let Some(f) = outputs.filter(|_| reuse_output).and_then(|o| o.features.as_ref()) {
                    Ok(f)
                } else {
                    scratch
                        .progressive
                        .as_ref()
                        .map(|p| &p.features)
                        .ok_or_else(|| {
                            missing("certified readout missing progressive scratch buffers")
                        })
                }
            }
            Self::ProgressiveCoarse => scratch
                .progressive
                .as_ref()
                .map(|p| &p.coarse)
                .ok_or_else(|| missing("certified readout missing progressive scratch buffers")),
            Self::ProgressiveFine => scratch
                .progressive
                .as_ref()
                .map(|p| &p.fine)
                .ok_or_else(|| missing("certified readout missing progressive scratch buffers")),
            Self::ProgressiveThresholdA => scratch
                .progressive
                .as_ref()
                .map(|p| &p.threshold_a)
                .ok_or_else(|| missing("certified readout missing progressive scratch buffers")),
            Self::ProgressiveThresholdB => scratch
                .progressive
                .as_ref()
                .map(|p| &p.threshold_b)
                .ok_or_else(|| missing("certified readout missing progressive scratch buffers")),
            Self::ProgressiveLength => scratch
                .progressive
                .as_ref()
                .map(|p| &p.length)
                .ok_or_else(|| missing("certified readout missing progressive scratch buffers")),
            Self::ScratchOutRows => Ok(&scratch.out_rows),
            Self::ScratchFeatureRows => scratch
                .feature_rows
                .as_ref()
                .ok_or_else(|| missing("missing scratch feature_rows buffer")),
            Self::ScratchSelectRows => scratch
                .select_rows
                .as_ref()
                .ok_or_else(|| missing("select_rows buffer missing")),
            Self::ScratchDraws => Ok(&scratch.draws),
            Self::ScratchTemperature => Ok(&scratch.temperature),
            Self::ScratchMask => scratch
                .mask
                .as_ref()
                .ok_or_else(|| missing("sampling mask buffer missing")),
            Self::ScratchSelectionLogits => scratch
                .selection_logits
                .as_ref()
                .ok_or_else(|| missing("selection logits buffer missing")),
            Self::ScratchShapingParams => scratch
                .shaping_params
                .as_ref()
                .ok_or_else(|| missing("shaping params buffer missing")),
            Self::ScratchShapingHistory => scratch
                .shaping_history
                .as_ref()
                .ok_or_else(|| missing("shaping history buffer missing")),
            Self::HistoryVisible(dom) => scratch
                .history_domains
                .get(dom)
                .map(|d| &d.visible)
                .ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "missing history domain {dom} upload buffers"
                    ))
                }),
            Self::HistoryVisibleSlice { domain, start, len } => scratch
                .history_domains
                .get(domain)
                .and_then(|d| d.visible_tiles.get(&(start, len)))
                .ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "missing history domain {domain} visible tile ({start}, {len})"
                    ))
                }),
            Self::HistoryFresh(dom) => scratch
                .history_domains
                .get(dom)
                .map(|d| &d.fresh)
                .ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "missing history domain {dom} upload buffers"
                    ))
                }),
            Self::HistoryDestinations(dom) => scratch
                .history_domains
                .get(dom)
                .map(|d| &d.destinations)
                .ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "missing history domain {dom} upload buffers"
                    ))
                }),
            Self::HistoryComplete(dom) => scratch
                .history_domains
                .get(dom)
                .map(|d| &d.complete)
                .ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "missing history domain {dom} upload buffers"
                    ))
                }),
            Self::HistoryCompleteSlice { domain, start, len } => scratch
                .history_domains
                .get(domain)
                .and_then(|d| d.complete_tiles.get(&(start, len)))
                .ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "missing history domain {domain} complete tile ({start}, {len})"
                    ))
                }),
            Self::HistoryUnitRanges(dom) => scratch
                .history_domains
                .get(dom)
                .map(|d| &d.unit_ranges)
                .ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "missing history domain {dom} upload buffers"
                    ))
                }),
            Self::RecurrentSegments => scratch
                .recurrent
                .as_ref()
                .map(|r| &r.segments)
                .ok_or_else(|| missing("missing recurrent upload tables")),
            Self::RecurrentStop => scratch
                .recurrent
                .as_ref()
                .map(|r| &r.stop)
                .ok_or_else(|| missing("missing recurrent upload tables")),
            Self::RecurrentPreviousBank => scratch
                .recurrent
                .as_ref()
                .map(|r| &r.previous_bank)
                .ok_or_else(|| missing("missing recurrent upload tables")),
            Self::RecurrentPreviousTape => scratch
                .recurrent
                .as_ref()
                .map(|r| &r.previous_tape)
                .ok_or_else(|| missing("missing recurrent upload tables")),
            Self::RecurrentFollowingBank => scratch
                .recurrent
                .as_ref()
                .map(|r| &r.following_bank)
                .ok_or_else(|| missing("missing recurrent upload tables")),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum StaticScalar {
    F32(f32),
    I32(i32),
    U32(u32),
    U64(u64),
    OptIndex(Option<u64>),
}

enum BoundArgTemplate {
    StaticTensor {
        name: &'static str,
        tensor: Tensor,
        mutable: bool,
    },
    StaticKvPlanes {
        name: &'static str,
        codes: Tensor,
        coeffs: Tensor,
        mutable: bool,
    },
    StaticRing {
        name: &'static str,
        ring: seismic::kernel::RingHandle,
    },
    StaticScalar {
        name: &'static str,
        value: StaticScalar,
    },
    StaticDim {
        name: &'static str,
        value: u64,
    },
    Absent {
        name: &'static str,
    },
    DynamicTensor {
        name: &'static str,
        slot: DynamicTensorSlot,
        mutable: bool,
    },
    /// Lease-issued physical ring record slot (`u32`) resolved per step from
    /// `BoundStepTemplate::live_ring_signals[signal_idx]`.
    DynamicRingSlot {
        name: &'static str,
        signal_idx: usize,
    },
    /// Lease-issued monotonic 64-bit ring epoch (`u64`) resolved per step from
    /// `BoundStepTemplate::live_ring_signals[signal_idx]`.
    DynamicRingEpoch {
        name: &'static str,
        signal_idx: usize,
    },
    /// Cross-launch `LeaseHandle` resolved per step from
    /// `StepRingGuard::pending[signal_idx]` for ring consumers (`routed_land`).
    DynamicRingLease {
        name: &'static str,
        signal_idx: usize,
    },
    /// Logical shape of an intra-region intermediate buffer elided by Option C
    /// region fusion (zero backing `Tensor` allocated; used only during template
    /// region-arg merging to derive `DispatchDimSource::FromTensorExtent`).
    ElidedShape {
        name: &'static str,
        shape: Vec<u64>,
    },
}

fn intern_region_param_name(name: &str) -> &'static str {
    static INTERNED: LazyLock<RwLock<HashSet<&'static str>>> =
        LazyLock::new(|| RwLock::new(HashSet::new()));
    if let Ok(guard) = INTERNED.read() {
        if let Some(&existing) = guard.get(name) {
            return existing;
        }
    }
    let mut guard = INTERNED.write().expect("intern_region_param_name lock");
    if let Some(&existing) = guard.get(name) {
        return existing;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    guard.insert(leaked);
    leaked
}

impl BoundArgTemplate {
    fn arg_name(&self) -> &'static str {
        match self {
            Self::StaticTensor { name, .. }
            | Self::StaticKvPlanes { name, .. }
            | Self::StaticRing { name, .. }
            | Self::StaticScalar { name, .. }
            | Self::StaticDim { name, .. }
            | Self::Absent { name }
            | Self::DynamicTensor { name, .. }
            | Self::DynamicRingSlot { name, .. }
            | Self::DynamicRingEpoch { name, .. }
            | Self::DynamicRingLease { name, .. }
            | Self::ElidedShape { name, .. } => name,
        }
    }

    fn clone_with_name(&self, new_name: &'static str) -> Self {
        match self {
            Self::StaticTensor {
                tensor, mutable, ..
            } => Self::StaticTensor {
                name: new_name,
                tensor: tensor.clone(),
                mutable: *mutable,
            },
            Self::StaticKvPlanes {
                codes,
                coeffs,
                mutable,
                ..
            } => Self::StaticKvPlanes {
                name: new_name,
                codes: codes.clone(),
                coeffs: coeffs.clone(),
                mutable: *mutable,
            },
            Self::StaticRing { ring, .. } => Self::StaticRing {
                name: new_name,
                ring: ring.clone(),
            },
            Self::StaticScalar { value, .. } => Self::StaticScalar {
                name: new_name,
                value: *value,
            },
            Self::StaticDim { value, .. } => Self::StaticDim {
                name: new_name,
                value: *value,
            },
            Self::Absent { .. } => Self::Absent { name: new_name },
            Self::DynamicTensor { slot, mutable, .. } => Self::DynamicTensor {
                name: new_name,
                slot: *slot,
                mutable: *mutable,
            },
            Self::DynamicRingSlot { signal_idx, .. } => Self::DynamicRingSlot {
                name: new_name,
                signal_idx: *signal_idx,
            },
            Self::DynamicRingEpoch { signal_idx, .. } => Self::DynamicRingEpoch {
                name: new_name,
                signal_idx: *signal_idx,
            },
            Self::DynamicRingLease { signal_idx, .. } => Self::DynamicRingLease {
                name: new_name,
                signal_idx: *signal_idx,
            },
            Self::ElidedShape { shape, .. } => Self::ElidedShape {
                name: new_name,
                shape: shape.clone(),
            },
        }
    }

    fn tensor_shape(&self) -> Option<&[u64]> {
        match self {
            Self::StaticTensor { tensor, .. } => Some(tensor.extents()),
            Self::StaticKvPlanes { codes, .. } => Some(codes.extents()),
            Self::ElidedShape { shape, .. } => Some(shape),
            _ => None,
        }
    }
}

struct BoundNodeTemplate {
    node: StepNodeId,
    formed: Arc<FormedCompiledKernel>,
    args: Vec<BoundArgTemplate>,
}

/// The bank encodes every layer from a single pinned snapshot. The program
/// owns the destination and decides when the upload generation is final.
pub(in crate::programs) struct LiveBankPlacement<T = Tensor> {
    bank: Arc<crate::experts::ExpertBank>,
    scope: WeightScope,
    num_experts: u64,
    bank_slots: u64,
    /// Optional host tier capacity `TR`.
    /// Each live `TierMap[e]` in `0..TR` encodes as `ExpertSlot::Tier(t)`.
    tier_limit: Option<u64>,
    /// The exact landing signal that can restore any deferred Tier choice.
    demand_signal: Option<usize>,
    destination: T,
}

impl<T> LiveBankPlacement<T> {
    pub(in crate::programs) fn new(
        bank: &Arc<crate::experts::ExpertBank>,
        scope: WeightScope,
        num_experts: u64,
        bank_slots: u64,
        tier_limit: Option<u64>,
        destination: T,
    ) -> Self {
        Self {
            bank: Arc::clone(bank),
            scope,
            num_experts,
            bank_slots,
            tier_limit,
            demand_signal: None,
            destination,
        }
    }

    fn encode(
        &self,
        snapshot: &crate::experts::BankPlacementSnapshot,
    ) -> Result<Vec<i32>, StepGraphError> {
        let stack = self.bank.streamed_stack(self.scope).map_err(StepGraphError::DispatchFailed)?;
        let values = snapshot
            .encode_layer(stack, self.num_experts, self.bank_slots, self.tier_limit)
            .map_err(StepGraphError::DispatchFailed)?;
        Ok(values)
    }
}

/// Each leased signal owns the planes and the one host operation that
/// supplies them. Only lease-lifetime tests use a ring with no payload.
#[derive(Clone)]
enum SignalService {
    File {
        planes: crate::experts::transport::FileLandingPlanes,
        bank: Arc<crate::experts::ExpertBank>,
        scope: WeightScope,
        routes: Tensor,
        sources: Tensor,
        tier_demand: Option<crate::experts::transport::TierDemand>,
    },
    Site(crate::experts::CpuSiteJob),
    #[cfg(test)]
    Unbound,
}

impl SignalService {
    fn bank(&self) -> Option<&Arc<crate::experts::ExpertBank>> {
        match self {
            Self::File { bank, .. } => Some(bank),
            Self::Site(job) => Some(&job.bank),
            #[cfg(test)]
            Self::Unbound => None,
        }
    }
}

struct PendingRingSignal {
    ring: seismic::kernel::RingHandle,
    lease: seismic::kernel::LeaseHandle,
    service: SignalService,
}

impl PendingRingSignal {
    fn key(&self) -> seismic::kernel::ChannelRecordKey {
        self.lease.key()
    }
}

/// Reservations, snapshot and host service share one retirement decision.
/// Before issue an abandoned preparation releases everything immediately.
/// Beginning submission arms the guard even while prepared actions borrow
/// its leases. From there only a proven drain permits reuse.
pub(in crate::programs) struct StepRingGuard {
    pending: Vec<PendingRingSignal>,
    step_snapshot_pin: Option<StepSnapshotPin>,
    service: std::cell::OnceCell<ExpertService>,
}

impl Drop for StepRingGuard {
    fn drop(&mut self) {
        if self.service.get().is_some() {
            // Unwind during or after issue, with no proof of completion.
            let _ = self.retire_inner(LandingOutcome::Unfenced);
            return;
        }
        for sig in self.pending.drain(..) {
            sig.ring
                .instance()
                .abort_device_signal(sig.lease);
        }
        if let Some(pin) = self.step_snapshot_pin.take() {
            pin.release();
        }
    }
}

impl StepRingGuard {
    /// Atomically snapshot + pin bank `Held` placements under a single residency
    /// lock hold, upload the immutable snapshot into all live placement tensors
    /// (never re-reading live `SlotMap` outside the lock!), and reserve per-step
    /// ring signal slots.
    ///
    /// Both the [`StepSnapshotPin`] and ring reservations remain owned by the
    /// returned [`StepRingGuard`]: dropping it before GPU submission cleanly
    /// releases the pin and aborts ring signals. Submitted steps transfer the
    /// entire guard to the completion waiter.
    pub(in crate::programs) fn reserve<T>(
        placements: &[LiveBankPlacement<T>],
        signals: &[LiveRingSignal],
        mut upload: impl FnMut(&T, &[u8]) -> Result<(), StepGraphError>,
    ) -> Result<StepRingGuard, StepGraphError> {
        let mut banks = placements.iter()
            .map(|placement| &placement.bank)
            .chain(signals.iter().filter_map(|signal| signal.service.bank()));
        let mut demand = Vec::new();
        let step_snapshot_pin = if let Some(bank) = banks.next() {
            if banks.any(|other| !Arc::ptr_eq(other, bank)) {
                return Err(StepGraphError::DispatchFailed(
                    "a routed step cannot bind placements from different expert banks".into(),
                ));
            }
            let mut requests = Vec::with_capacity(signals.len());
            for signal in signals {
                if let SignalService::File { scope, planes, .. } = &signal.service {
                    let stack = bank.streamed_stack(*scope).map_err(StepGraphError::DispatchFailed)?;
                    requests.push((stack, planes.staging_up.extents()[0] as usize));
                }
            }
            let candidates = placements.iter().filter_map(|live| {
                let index = live.demand_signal?;
                let SignalService::File { routes, .. } = &signals[index].service else {
                    unreachable!("a tier placement names its selector's landing")
                };
                Some((index, live.scope, routes.extents()[1] as usize))
            });
            let (snapshot, pin, admitted) = bank.snapshot_and_pin_for_step(&requests, candidates)
                .map_err(StepGraphError::DispatchFailed)?;
            let mut admitted = admitted.into_iter().peekable();
            for live in placements {
                let result = live.encode(&snapshot).and_then(|mut values| {
                    if let Some(index) = admitted.next_if(|i| Some(*i) == live.demand_signal) {
                        // The selector signals exactly the absent choices.
                        // Hold the original placement through the same lease
                        // so denied copies can return mapped ExpertSlots.
                        demand.push((index, crate::experts::transport::TierDemand::defer(&mut values)));
                    }
                    upload(&live.destination, &i32_bytes(&values))
                });
                if let Err(err) = result {
                    pin.release();
                    return Err(err);
                }
            }
            #[cfg(test)]
            if signals.iter().any(|signal| matches!(
                &signal.service,
                SignalService::File { scope: WeightScope::TargetSublayer(_) | WeightScope::TargetBranch { .. }, routes, .. }
                    if routes.extents()[0] <= magnitude_kernels::entries::constants::VERIFY_ROWS
            )) && !requests.is_empty() && requests.iter().all(|&(stack, _)| {
                snapshot.held_slots[stack].iter().all(Option::is_some)
            }) {
                bank.note_direct_decode();
            }
            Some(pin)
        } else {
            None
        };
        let mut guard = StepRingGuard {
            pending: Vec::with_capacity(signals.len()),
            step_snapshot_pin,
            service: std::cell::OnceCell::new(),
        };
        for sig in signals {
            sig.reserve(&mut guard)?;
        }
        for (index, original) in demand {
            let SignalService::File { tier_demand, .. } = &mut guard.pending[index].service else {
                unreachable!("a tier placement reserves a landing")
            };
            assert!(tier_demand.replace(original).is_none());
        }
        Ok(guard)
    }

    pub(crate) fn empty() -> Self {
        Self {
            pending: Vec::new(),
            step_snapshot_pin: None,
            service: std::cell::OnceCell::new(),
        }
    }

    pub(in crate::programs) fn lease(&self, index: usize) -> &seismic::kernel::LeaseHandle {
        &self.pending[index].lease
    }

    pub(super) fn has_reservations(&self) -> bool {
        !self.pending.is_empty() || self.step_snapshot_pin.is_some()
    }

    /// This guard alone knows whether the runtime was entered. Failed
    /// preparation drops reservations normally. Once armed, disposition
    /// follows only the runtime's physical result, including on cancellation.
    pub(in crate::programs) fn finish(self, result: Result<(), crate::DeviceError>) -> Result<(), crate::DeviceError> {
        if self.service.get().is_none() {
            return result;
        }
        let service = self.retire(LandingOutcome::for_step(&result))
            .map_err(crate::DeviceError::Execution);
        crate::completion::join_retirement(result, service)
    }

    pub(in crate::programs) fn retire(mut self, outcome: LandingOutcome) -> Result<(), String> {
        self.retire_inner(outcome)
    }

    fn retire_inner(&mut self, outcome: LandingOutcome) -> Result<(), String> {
        if !self.has_reservations() {
            return Ok(());
        }
        let service = self.service.take().expect("retiring an issued step");
        // Disarm the preparation path before touching the service. Unwinding
        // drops these issued leases without marking the producer drained.
        let mut pending = std::mem::take(&mut self.pending);
        let snapshot = self.step_snapshot_pin.take();
        // Wake a waiting device before joining a publisher that may itself
        // need device progress. An unfenced lease stays pinned by its ring.
        if outcome == LandingOutcome::Unfenced {
            for sig in pending.drain(..) {
                sig.ring.instance().quarantine_device_signal(sig.lease);
            }
        }
        // Drained headers can be reused only after the last host publisher.
        let result = service.retire(outcome);
        for sig in pending {
            sig.ring.instance().complete_device_signal(sig.lease);
        }
        if let Some(pin) = snapshot {
            pin.finish(outcome != LandingOutcome::Unfenced);
        }
        result.map(|_| ())
    }

    /// Arm the guard and start servicing before either submission path can
    /// issue a device signal. Prepared actions still borrow the leases.
    pub(in crate::programs) fn begin_submission(&self) {
        if !self.has_reservations() {
            return;
        }
        let jobs: Vec<crate::experts::transport::SignalJob> = self
            .pending
            .iter()
            .enumerate()
            .filter_map(|(index, sig)| {
                // The selector signals a file request only for an absent
                // local source. A fully covered placement needs no poller.
                if matches!(sig.service, SignalService::File { .. })
                    && self.step_snapshot_pin.as_ref().is_some_and(|pin| !pin.needs_landing())
                {
                    return None;
                }
                let work = match sig.service.clone() {
                    SignalService::File { bank, scope, planes, routes, sources, tier_demand } => {
                        let ordered_stage = match scope {
                            WeightScope::TargetSublayer(s) | WeightScope::TargetBranch { sublayer: s, .. } => Some(s.block as usize),
                            // DraftGraph chains each call to the previous tail,
                            // including repeated visits to one physical layer.
                            WeightScope::DraftSublayer(_) | WeightScope::HeadSublayer(_)
                            | WeightScope::HeadBranch { .. } => Some(index),
                            _ => None,
                        };
                        SignalWork::File {
                            ordered_stage,
                            produce: Box::new(move |step| bank.stage_file_landing(step, scope, &routes, &sources, &planes, tier_demand.as_ref())),
                        }
                    }
                    SignalService::Site(job) => SignalWork::Site(job),
                    #[cfg(test)]
                    SignalService::Unbound => return None,
                };
                Some(crate::experts::transport::SignalJob {
                    ring: sig.ring.clone(),
                    key: sig.key(),
                    work,
                })
            })
            .collect();
        let step = self.step_snapshot_pin.as_ref().map_or(0, StepSnapshotPin::step_id);
        let handle = crate::experts::transport::ExpertTransport::serve_signals(jobs, step);
        assert!(self.service.set(handle).is_ok(), "step issued twice");
    }
}

pub(in crate::programs) struct LiveRingSignal {
    ring: seismic::kernel::RingHandle,
    /// Per-layer payload planes and host service binding
    /// attached immutably to each issued `(ring_instance_id, physical_record, epoch)`
    /// lease by the completion owner for that epoch.
    service: SignalService,
}

impl LiveRingSignal {
    pub(in crate::programs) fn for_file(
        ring: seismic::kernel::RingHandle,
        bank: Arc<crate::experts::ExpertBank>,
        scope: WeightScope,
        planes: crate::experts::transport::FileLandingPlanes,
        routes: Tensor,
        sources: Tensor,
    ) -> Self {
        Self { ring, service: SignalService::File { planes, bank, scope, routes, sources, tier_demand: None } }
    }

    fn for_site(
        ring: seismic::kernel::RingHandle,
        bank: Arc<crate::experts::ExpertBank>,
        scope: WeightScope,
        rows: Tensor,
        assignments: Tensor,
        routes: Tensor,
        scores: Tensor,
        output: Tensor,
    ) -> Result<Self, StepGraphError> {
        let job = crate::experts::CpuSiteJob::new(bank, scope, rows, assignments, routes, scores, output)
            .map_err(StepGraphError::DispatchFailed)?;
        Ok(Self { ring, service: SignalService::Site(job) })
    }

    #[cfg(test)]
    fn new(ring: seismic::kernel::RingHandle) -> Self {
        Self { ring, service: SignalService::Unbound }
    }

    /// A reservation and its payload pin are inseparable through retirement.
    fn reserve(&self, guard: &mut StepRingGuard) -> Result<(), StepGraphError> {
        let _ = self.ring.poll_reclaim();
        let (lease, _) = match &self.service {
            SignalService::File { planes, .. } => planes.reserve_and_bind(&self.ring),
            SignalService::Site(job) => job.reserve_and_bind(&self.ring),
            #[cfg(test)]
            SignalService::Unbound => self.ring.instance().reserve_device_signal(Vec::new())
                .map_err(|err| err.to_string()),
        }.map_err(StepGraphError::DispatchFailed)?;
        guard.pending.push(PendingRingSignal {
            ring: self.ring.clone(),
            lease,
            service: self.service.clone(),
        });
        Ok(())
    }
}

static NEXT_WARM_SNAPSHOT_ID: AtomicU64 = AtomicU64::new(1);
const WARM_TEMPLATE_SNAPSHOT_CAP: usize = 8;

/// Bound once per step shape and state backing. Submission refreshes the
/// dynamic tensor ports and live placements before issuing any device work.
pub(crate) struct BoundStepTemplate {
    state_identity: StateBackingIdentity,
    cached_state_generation: Option<u64>,
    dispatch_rows: usize,
    live_placements: Vec<LiveBankPlacement>,
    live_ring_signals: Vec<LiveRingSignal>,
    nodes: Vec<BoundNodeTemplate>,
    reductions: Vec<BoundReduction>,
    /// Deduplicated dynamic tensor slots referenced across `nodes`, compiled
    /// once at template build for O(unique dynamic slots) warm-replay matching.
    dynamic_slots: Vec<DynamicTensorSlot>,
    /// Dense `StepNodeId.0 -> nodes[idx]` index for O(1) formed-kernel lookup
    /// during warm direct-batch replay.
    node_formed_lookup: Vec<Option<usize>>,
    /// Bounded LRU mapping exact weak [`TensorIdentity`] tuples for
    /// `dynamic_slots` to monotonic `snapshot_id`s in [`CompiledStepPlan`].
    warm_snapshots: Vec<(Vec<seismic::step::decoder::TensorIdentity>, u64)>,
}

impl BoundStepTemplate {
    #[inline]
    pub(crate) fn dispatch_rows(&self) -> usize {
        self.dispatch_rows
    }

    #[inline]
    pub(crate) fn has_reservations(&self) -> bool {
        !self.live_placements.is_empty() || !self.live_ring_signals.is_empty()
    }

    #[inline]
    pub(crate) fn reduction_count(&self) -> usize {
        self.reductions.len()
    }

    #[inline]
    pub(crate) fn formed_for_node(&self, node: StepNodeId) -> Option<&FormedCompiledKernel> {
        let idx = (*self.node_formed_lookup.get(node.0 as usize)?)?;
        Some(self.nodes[idx].formed.as_ref())
    }

    /// Resolve the monotonic `snapshot_id` for this `(template, scratch, outputs)`
    /// binding in O(unique dynamic slots) using weak [`TensorIdentity`] pointer
    /// comparisons with zero steady-state heap allocations.
    pub(crate) fn resolve_warm_snapshot_id(
        &mut self,
        scratch: &StepScratchBuffers,
        outputs: Option<&StepOutputBuffers>,
    ) -> Result<u64, StepGraphError> {
        if let Some(pos) = self.warm_snapshots.iter().rposition(|(ids, _)| {
            ids.len() == self.dynamic_slots.len()
                && ids
                    .iter()
                    .zip(self.dynamic_slots.iter())
                    .all(|(id, &slot)| {
                        slot.resolve(scratch, outputs)
                            .is_ok_and(|tensor| id.matches(tensor))
                    })
        }) {
            let entry = self.warm_snapshots.remove(pos);
            let id = entry.1;
            self.warm_snapshots.push(entry);
            return Ok(id);
        }
        let mut ids = Vec::with_capacity(self.dynamic_slots.len());
        for &slot in &self.dynamic_slots {
            let tensor = slot.resolve(scratch, outputs)?;
            ids.push(seismic::step::decoder::TensorIdentity::of(tensor));
        }
        let snapshot_id = NEXT_WARM_SNAPSHOT_ID.fetch_add(1, Ordering::Relaxed);
        if self.warm_snapshots.len() >= WARM_TEMPLATE_SNAPSHOT_CAP {
            self.warm_snapshots.remove(0);
        }
        self.warm_snapshots.push((ids, snapshot_id));
        Ok(snapshot_id)
    }

    #[inline]
    pub(crate) fn cached_state_generation(&self) -> Option<u64> {
        self.cached_state_generation
    }

    #[inline]
    pub(crate) fn set_cached_state_generation(&mut self, generation: Option<u64>) {
        self.cached_state_generation = generation;
    }

    #[inline]
    pub(crate) fn matches_identity(&self, identity: &StateBackingIdentity) -> bool {
        self.state_identity == *identity
    }

    #[inline]
    pub(crate) fn matches_bindings(&self, state: &StateBindings) -> bool {
        self.state_identity.matches_bindings(state)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn reserve_signals(&self) -> Result<ReservedStep<'_>, StepGraphError> {
        let guard = StepRingGuard::reserve(
            &self.live_placements,
            &self.live_ring_signals,
            |tensor, bytes| {
                // Each cached placement owns an independent upload allocation.
                tensor.clone().write_from_host(bytes).map_err(|e| {
                    StepGraphError::DispatchFailed(format!("upload bank placement: {e}"))
                })?;
                seismic::kernel::record_host_tensor_shadow(tensor, bytes);
                Ok(())
            },
        )?;
        Ok(ReservedStep { template: self, guard })
    }
}

/// Slot indices are local to a template. A reservation can only materialize
/// that template, and all action borrows end before its leases are released.
pub(crate) struct ReservedStep<'a> {
    template: &'a BoundStepTemplate,
    pub(super) guard: StepRingGuard,
}

impl ReservedStep<'_> {
    pub(crate) fn materialize_actions<'a>(
        &'a self,
        scratch: &'a StepScratchBuffers,
        outputs: Option<&'a StepOutputBuffers>,
    ) -> Result<HashMap<StepNodeId, StepNodeAction<'a>>, StepGraphError> {
        let guard = &self.guard;
        let mut actions = HashMap::with_capacity(self.template.nodes.len());
        for node_tpl in &self.template.nodes {
            let mut enc = DispatchEncoder::with_capacity(node_tpl.args.len(), 0);
            for arg in &node_tpl.args {
                match arg {
                    BoundArgTemplate::StaticTensor {
                        name,
                        tensor,
                        mutable,
                    } => enc.push_tensor(name, tensor, *mutable),
                    BoundArgTemplate::StaticKvPlanes {
                        name,
                        codes,
                        coeffs,
                        mutable,
                    } => enc.push_kv_planes(name, codes, coeffs, *mutable),
                    BoundArgTemplate::StaticRing { name, ring } => enc.push_ring(name, ring),
                    BoundArgTemplate::StaticScalar { name, value } => match *value {
                        StaticScalar::F32(v) => enc.push_scalar_f32(name, v),
                        StaticScalar::I32(v) => enc.push_scalar_i32(name, v),
                        StaticScalar::U32(v) => enc.push_scalar_u32(name, v),
                        StaticScalar::U64(v) => enc.push_scalar_u64(name, v),
                        StaticScalar::OptIndex(v) => enc.push_scalar_opt_index(name, v),
                    },
                    BoundArgTemplate::StaticDim { name, value } => enc.push_dim(name, *value),
                    BoundArgTemplate::Absent { name } => enc.push_opt_tensor(name, None, false),
                    BoundArgTemplate::DynamicTensor {
                        name,
                        slot,
                        mutable,
                    } => {
                        let tensor = slot.resolve(scratch, outputs)?;
                        enc.push_tensor(name, tensor, *mutable);
                    }
                    BoundArgTemplate::DynamicRingSlot { name, signal_idx } => {
                        enc.push_scalar_u32(name, guard.pending[*signal_idx].key().physical_record);
                    }
                    BoundArgTemplate::DynamicRingEpoch { name, signal_idx } => {
                        enc.push_scalar_u64(name, guard.pending[*signal_idx].key().epoch);
                    }
                    BoundArgTemplate::DynamicRingLease { name, signal_idx } => {
                        enc.push_lease(name, &guard.pending[*signal_idx].lease);
                    }
                    BoundArgTemplate::ElidedShape { name, .. } => {
                        return Err(StepGraphError::DispatchFailed(format!(
                            "elided intermediate port `{name}` reached materialize_actions"
                        )));
                    }
                }
            }
            actions.insert(
                node_tpl.node,
                seismic::step::action(node_tpl.formed.as_ref(), enc, None),
            );
        }
        Ok(actions)
    }
}

struct TemplateArgBuilder {
    args: Vec<BoundArgTemplate>,
}

impl TemplateArgBuilder {
    #[inline]
    fn with_capacity(cap: usize) -> Self {
        Self {
            args: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn push_dim(&mut self, name: &'static str, value: u64) {
        self.args.push(BoundArgTemplate::StaticDim { name, value });
    }

    #[inline]
    fn push_dynamic_ring_slot(&mut self, name: &'static str, signal_idx: usize) {
        self.args
            .push(BoundArgTemplate::DynamicRingSlot { name, signal_idx });
    }

    #[inline]
    fn push_dynamic_ring_epoch(&mut self, name: &'static str, signal_idx: usize) {
        self.args
            .push(BoundArgTemplate::DynamicRingEpoch { name, signal_idx });
    }

    #[inline]
    fn push_dynamic_ring_lease(&mut self, name: &'static str, signal_idx: usize) {
        self.args
            .push(BoundArgTemplate::DynamicRingLease { name, signal_idx });
    }

    #[inline]
    fn push_tensor(&mut self, name: &'static str, tensor: &Tensor, mutable: bool) {
        self.args.push(BoundArgTemplate::StaticTensor {
            name,
            tensor: tensor.clone(),
            mutable,
        });
    }

    #[inline]
    fn push_tensor_or_elided(
        &mut self,
        name: &'static str,
        tensor: Option<&Tensor>,
        elided_shape: &[u64],
        mutable: bool,
    ) {
        match tensor {
            Some(t) => self.push_tensor(name, t, mutable),
            None => self.args.push(BoundArgTemplate::ElidedShape {
                name,
                shape: elided_shape.to_vec(),
            }),
        }
    }

    #[inline]
    fn push_opt_tensor(&mut self, name: &'static str, tensor: Option<&Tensor>, mutable: bool) {
        match tensor {
            Some(t) => self.push_tensor(name, t, mutable),
            None => self.args.push(BoundArgTemplate::Absent { name }),
        }
    }

    fn push_bound(&mut self, name: &'static str, weight: &WeightBinding) {
        self.push_opt_tensor(name, weight.bound.as_ref().map(|b| b.tensor()), false);
    }

    fn push_expansion_companions(&mut self, gate: &WeightBinding, up: &WeightBinding) {
        self.push_opt_tensor("gate_scale", gate.scale.as_ref().map(|s| s.tensor()), false);
        self.push_opt_tensor("up_scale", up.scale.as_ref().map(|s| s.tensor()), false);
        self.push_bound("gate_bound", gate);
        self.push_bound("up_bound", up);
    }

    #[inline]
    fn push_kv_planes(
        &mut self,
        name: &'static str,
        codes: &Tensor,
        coeffs: &Tensor,
        mutable: bool,
    ) {
        self.args.push(BoundArgTemplate::StaticKvPlanes {
            name,
            codes: codes.clone(),
            coeffs: coeffs.clone(),
            mutable,
        });
    }

    #[inline]
    fn push_opt_kv_planes(
        &mut self,
        name: &'static str,
        planes: Option<(&Tensor, &Tensor)>,
        mutable: bool,
    ) {
        match planes {
            Some((codes, coeffs)) => self.push_kv_planes(name, codes, coeffs, mutable),
            None => self.args.push(BoundArgTemplate::Absent { name }),
        }
    }

    #[inline]
    fn push_dynamic_tensor(
        &mut self,
        name: &'static str,
        slot: DynamicTensorSlot,
        mutable: bool,
    ) {
        self.args.push(BoundArgTemplate::DynamicTensor {
            name,
            slot,
            mutable,
        });
    }

    #[inline]
    fn push_ring(&mut self, name: &'static str, ring: seismic::kernel::RingHandle) {
        self.args.push(BoundArgTemplate::StaticRing { name, ring });
    }

    #[inline]
    fn push_scalar_f32(&mut self, name: &'static str, val: f32) {
        self.args.push(BoundArgTemplate::StaticScalar {
            name,
            value: StaticScalar::F32(val),
        });
    }

    #[inline]
    fn push_scalar_i32(&mut self, name: &'static str, val: i32) {
        self.args.push(BoundArgTemplate::StaticScalar {
            name,
            value: StaticScalar::I32(val),
        });
    }

    #[inline]
    fn push_scalar_u32(&mut self, name: &'static str, val: u32) {
        self.args.push(BoundArgTemplate::StaticScalar {
            name,
            value: StaticScalar::U32(val),
        });
    }

    #[inline]
    fn push_scalar_u64(&mut self, name: &'static str, val: u64) {
        self.args.push(BoundArgTemplate::StaticScalar {
            name,
            value: StaticScalar::U64(val),
        });
    }

    #[inline]
    fn push_scalar_opt_index(&mut self, name: &'static str, val: Option<u64>) {
        self.args.push(BoundArgTemplate::StaticScalar {
            name,
            value: StaticScalar::OptIndex(val),
        });
    }
}

/// Per-operator argument bindings collected in `StepNodeId` order without
/// fetching or discarding singleton [`FormedCompiledKernel`]s (Astra `mbafcv`).
struct BoundReduction {
    node: StepNodeId,
    rank: seismic::kernel::RankId,
    source: Tensor,
    destination: Tensor,
}

impl BoundStepTemplate {
    pub(super) fn collective_bindings(
        &self,
        precision: seismic::step::CollectivePrecisionPolicy,
    ) -> HashMap<StepNodeId, seismic::step::DirectedCollectiveBinding<'_>> {
        use seismic::group::CollectiveDType;
        use seismic::step::{directed_endpoint, DirectedCollectiveBinding};
        self.reductions.iter().map(|reduction| {
            (reduction.node, DirectedCollectiveBinding {
                precision,
                dtype: CollectiveDType::F32,
                endpoints: vec![directed_endpoint(
                    reduction.rank,
                    Some(&reduction.source),
                    Some(&reduction.destination),
                )],
            })
        }).collect()
    }
}

fn bind_rank_reductions(
    layout: &StepGraphLayout, plan: &TargetProgramPlan, scratch: &StepScratchBuffers,
    fused: &FusedStepPlan, nodes: &mut [BoundNodeArgs],
) -> Result<Vec<BoundReduction>, StepGraphError> {
    use super::reduction::ReductionBase;
    let Some(shard) = plan.shard() else { return Ok(Vec::new()) };
    let mut by_id: HashMap<_, _> = nodes.iter_mut().map(|n| (n.node, n)).collect();
    let mut out = Vec::with_capacity(layout.reductions.len());
    for reduction in &layout.reductions {
        let source = by_id[&reduction.after].args.iter().find_map(|arg| match arg {
            BoundArgTemplate::StaticTensor { name: "out", tensor, mutable: true } => Some(tensor.clone()),
            _ => None,
        }).ok_or_else(|| StepGraphError::DispatchFailed(
            format!("missing projection output at {:?}", reduction.after)))?;
        let mut zero_input = |node, name| -> Result<Tensor, StepGraphError> {
            let args = &mut by_id.get_mut(&node).expect("reduction producer bound").args;
            let input = args.iter_mut().find_map(|arg| match arg {
                BoundArgTemplate::StaticTensor { name: input, tensor, mutable: false } if *input == name => Some(tensor),
                _ => None,
            }).ok_or_else(|| StepGraphError::DispatchFailed(
                format!("missing reduction residual {node:?}.{name}")))?;
            let zero = if input.extents().len() == 2 {
                scratch.zero_hidden.as_ref()
            } else {
                scratch.zero_hidden_3d.as_ref()
            }.expect("mesh residual zero allocated");
            assert_eq!(zero.extents(), input.extents());
            Ok(std::mem::replace(input, zero.clone()))
        };
        let destination = match reduction.base {
            ReductionBase::Projection => source.clone(),
            ReductionBase::Residual { producer, input } => zero_input(producer, input)?,
        };
        out.push(BoundReduction {
            node: fused.reduction_nodes()[&reduction.after],
            rank: seismic::kernel::RankId(shard.rank as u32),
            source,
            destination,
        });
    }
    out.sort_by_key(|r| r.node.0);
    Ok(out)
}

struct BoundNodeArgs {
    node: StepNodeId,
    args: Vec<BoundArgTemplate>,
}

#[inline]
fn bind_node_args(
    nodes: &mut Vec<BoundNodeArgs>,
    node: StepNodeId,
    encoded: TemplateArgBuilder,
) {
    nodes.push(BoundNodeArgs {
        node,
        args: encoded.args,
    });
}

fn require_weight<'a>(
    weights: &'a TargetWeights,
    block: usize,
    sublayer: usize,
    kind: WeightKind,
) -> Result<&'a WeightBinding, StepGraphError> {
    weights
        .sublayer_weight(block as u32, sublayer as u32, kind)
        .ok_or_else(|| {
            StepGraphError::DispatchFailed(format!(
                "target missing weight {kind:?} for block {block} sublayer {sublayer}"
            ))
        })
}

fn require_role<'a>(
    weights: &'a TargetWeights,
    role: WeightRole,
) -> Result<&'a WeightBinding, StepGraphError> {
    weights.role(role).ok_or_else(|| {
        StepGraphError::DispatchFailed(format!("target missing weight role {role:?}"))
    })
}

fn f16_bits_to_f32_scalar(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e = 127i32 - 14;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            sign | ((e as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

fn read_layer_scale_scalar(
    weights: &TargetWeights,
    block: usize,
    sublayer: usize,
) -> Result<f32, StepGraphError> {
    let w = require_weight(weights, block, sublayer, WeightKind::LayerScale)?;
    let bytes = w.values.tensor().read_to_host().map_err(|e| {
        StepGraphError::DispatchFailed(format!(
            "read LayerScale for block {block} sublayer {sublayer}: {e}"
        ))
    })?;
    match w.values.element().dtype() {
        Some(seismic::DType::F32) if bytes.len() >= 4 => {
            Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        Some(seismic::DType::F16) if bytes.len() >= 2 => {
            Ok(f16_bits_to_f32_scalar(u16::from_le_bytes([bytes[0], bytes[1]])))
        }
        Some(seismic::DType::BF16) if bytes.len() >= 2 => {
            let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
            Ok(f32::from_bits(u32::from(bits) << 16))
        }
        other => Err(StepGraphError::DispatchFailed(format!(
            "unsupported LayerScale dtype {other:?} (bytes={}) for block {block} sublayer {sublayer}",
            bytes.len()
        ))),
    }
}

fn push_kv_history_args(
    enc: &mut TemplateArgBuilder,
    hk: KvHistoryBinding<'_>,
    hv: Option<KvHistoryBinding<'_>>,
) {
    match hk {
        KvHistoryBinding::Dense(p) => enc.push_tensor("history_k", p.binding.tensor(), true),
        KvHistoryBinding::Affine { codes, coeffs } => {
            enc.push_kv_planes(
                "history_k",
                codes.binding.tensor(),
                coeffs.binding.tensor(),
                true,
            );
        }
    }
    match hv {
        None => enc.push_opt_tensor("history_v", None, true),
        Some(KvHistoryBinding::Dense(p)) => {
            enc.push_opt_tensor("history_v", Some(p.binding.tensor()), true);
        }
        Some(KvHistoryBinding::Affine { codes, coeffs }) => {
            enc.push_opt_kv_planes(
                "history_v",
                Some((codes.binding.tensor(), coeffs.binding.tensor())),
                true,
            );
        }
    }
}

fn require_stream_view<'a>(
    weights: &'a TargetWeights,
    role: WeightRole,
) -> Result<&'a Tensor, StepGraphError> {
    weights.stream_views.get(&role).ok_or_else(|| {
        StepGraphError::DispatchFailed(format!(
            "target missing reshaped stream view for {role:?}"
        ))
    })
}

/// Allocate a `Contract::Upload` host-mapped tensor and populate it with
/// `bytes` via zero-copy CPU `memcpy` (`write_from_host`), avoiding blocking
/// PCIe sync round-trips on discrete GPUs.
fn upload_from_host(
    charges: &Charges,
    element: Element,
    extents: &[u64],
    bytes: &[u8],
) -> Result<Tensor, seismic::TensorError> {
    let mut t = Tensor::upload(charges, element, extents)?;
    if !bytes.is_empty() {
        t.write_from_host(bytes)?;
    }
    Ok(t)
}

/// Allocate the placement once. Its first and every later population
/// belong to the reservation of the step that will consume it.
fn register_live_bank_placement_1d(
    live_placements: &mut Vec<LiveBankPlacement>,
    bank: &Arc<crate::experts::ExpertBank>,
    scope: WeightScope,
    num_experts: u64,
    bank_slots: u64,
    tier_limit: Option<u64>,
    demand_signal: Option<usize>,
    charges: &Charges,
) -> Result<Tensor, StepGraphError> {
    let tensor = Tensor::upload(charges, Element::i32(), &[num_experts])
        .map_err(|e| StepGraphError::DispatchFailed(format!("allocate bank 1D placement: {e}")))?;
    let mut live = LiveBankPlacement::new(bank, scope, num_experts, bank_slots, tier_limit, tensor.clone());
    live.demand_signal = demand_signal;
    live_placements.push(live);
    Ok(tensor)
}

fn bank_tier_part<'a>(
    bank: &'a crate::experts::ExpertBank,
    scope: WeightScope,
    kind: crate::planning::RoutedTensor,
    block_idx: usize,
) -> Result<&'a Tensor, StepGraphError> {
    bank.tier_tensor(scope, kind)
        .map_err(|e| {
            StepGraphError::DispatchFailed(format!(
                "block {block_idx} bank tier {kind:?} part: {e}"
            ))
        })
}

/// One choice table serves routing, resident ownership and the streaming
/// service. Expert inputs use the resolved table without changing probe IDs.
impl<T> RoutedScratch<T> {
    fn expert_input(&self) -> &T {
        self.rotated_input
            .as_ref()
            .or(self.latent_input.as_ref())
            .unwrap_or(&self.normalized)
    }

    fn expert_routes(&self) -> &T {
        self.local.as_ref().unwrap_or(&self.routes)
    }

    fn push_expert_sources(&self, args: &mut TemplateArgBuilder, name: &'static str)
    where
        T: workload::TemplateView,
    {
        match &self.sources {
            Some(t) => args.push_view(name, t, false),
            None => self.routes.push_sources(args, name),
        }
    }
}

// An Index<E> producer proves that every word is a nonnegative Bank(e).
// ExpertSlot has a signed ABI so it can also represent Absent and Tier.
fn resident_sources(routes: &Tensor) -> Tensor {
    routes
        .region(Element::i32(), routes.extents(), 0)
        .expect("contiguous u32 routes have a matching i32 slot view")
}

// The physical matrix stacks each group's output rows. Preserve its
// resident representation and activation rounding at the group boundary.
fn bind_grouped_projection<T: workload::TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    node: StepNodeId,
    source: &T,
    weight: &WeightBinding,
    out: &T,
    groups: u64,
) -> Result<(), StepGraphError> {
    let matrix = weight.values.tensor();
    let [rows, k] = *matrix.extents() else {
        return Err(StepGraphError::DispatchFailed(format!(
            "projection requires a stacked matrix, got {:?}", matrix.extents()
        )));
    };
    let rank = rows.checked_div(groups).filter(|_| rows.is_multiple_of(groups))
        .ok_or_else(|| StepGraphError::DispatchFailed(format!(
            "projection cannot split {rows} rows across {groups} groups"
        )))?;
    let m = source.extents()[0];
    let view = |t: &T, shape: [u64; 3]| {
        t.reshape(&shape)
            .map_err(|e| StepGraphError::DispatchFailed(format!("grouped projection view: {e}")))
    };
    let mut args = TemplateArgBuilder::with_capacity(5);
    args.push_view("source", &view(source, [m, groups, k])?, false);
    let grouped = matrix
        .reshape(&[groups, rank, k])
        .map_err(|e| StepGraphError::DispatchFailed(format!("grouped projection weight: {e}")))?;
    args.push_view("weight", &grouped, false);
    args.push_opt_tensor(
        "weight_scale",
        weight.scale.as_ref().map(|s| s.tensor()),
        false,
    );
    args.push_bound("weight_bound", weight);
    args.push_view("out", &view(out, [m, groups, rank])?, true);
    bind_node_args(nodes, node, args);
    Ok(())
}

fn bind_routed_output<T: workload::TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    node: StepNodeId,
    residual: &T,
    product: &T,
    weight: &WeightBinding,
    rows: &T,
    out: &T,
) {
    let mut enc = TemplateArgBuilder::with_capacity(8);
    enc.push_view("residual", residual, false);
    enc.push_opt_tensor("inject", None, false);
    enc.push_view("product", product, false);
    enc.push_view("down_weight", weight.values.tensor(), false);
    enc.push_view("out_rows", rows, false);
    enc.push_opt_tensor(
        "down_scale",
        weight.scale.as_ref().map(|s| s.tensor()),
        false,
    );
    enc.push_bound("down_bound", weight);
    enc.push_view("out", out, true);
    bind_node_args(nodes, node, enc);
}

fn bind_routed_rotations<T: workload::TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    stage: &compiled_ops::GeneralRoutedStageNodes,
    scratch: &RoutedScratch<T>,
    basis: Option<RoutedInputBasis>,
) -> Result<(), StepGraphError> {
    let Some(RoutedInputBasis::Rht256 { seed, layer }) = basis else {
        assert!(stage.rotate_input.is_none());
        return Ok(());
    };
    let mut bind = |node, role, input: &T, result: &T| {
        let mut args = TemplateArgBuilder::with_capacity(6);
        args.push_view("input", input, false);
        args.push_scalar_u64("seed", seed);
        args.push_scalar_u32("layer", layer);
        args.push_scalar_u32("role", role);
        args.push_scalar_u32("block_offset", 0);
        args.push_view("result", result, true);
        bind_node_args(nodes, node, args);
    };
    bind(
        stage.rotate_input.expect("basis stage"),
        0,
        scratch.latent_input.as_ref().unwrap_or(&scratch.normalized),
        scratch.expert_input(),
    );
    // Grouped expansion owns its second rotation. Decode publishes [M,K,F].
    if let Some(node) = stage.rotate_product {
        let flat = |t: &T| {
            let d = t.extents();
            t.reshape(&[d[0] * d[1], d[2]])
                .map_err(|e| StepGraphError::DispatchFailed(format!("RHT product view: {e}")))
        };
        bind(
            node,
            1,
            &flat(scratch.expert_product.as_ref().expect("decode product"))?,
            &flat(scratch.rotated_product.as_ref().expect("decode rotation"))?,
        );
    }
    Ok(())
}

enum SiteSignal {
    Live(usize),
    Projected,
}
impl SiteSignal {
    fn bind(self, enc:&mut TemplateArgBuilder) {
        if let Self::Live(index)=self {
            enc.push_dynamic_ring_lease("site_ticket", index);
        }
    }
}

struct ExpertInputs<'a,W=Tensor> {
    gate: Option<&'a W>,
    up: &'a W,
    down: &'a W,
    gate_scale: Option<&'a W>,
    up_scale: Option<&'a W>,
    tier_gate: Option<&'a W>,
    tier_up: Option<&'a W>,
    tier_down: Option<&'a W>,
}

impl<'a> ExpertInputs<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        block: usize,
        scope: WeightScope,
        tier: Option<&'a crate::experts::ExpertBank>,
        gate: Option<&'a Tensor>,
        up: &'a Tensor,
        down: &'a Tensor,
        gate_scale: Option<&'a Tensor>,
        up_scale: Option<&'a Tensor>,
    ) -> Result<Self, StepGraphError> {
        use crate::planning::RoutedTensor;
        let part = |kind| {
            tier.map(|bank| bank_tier_part(bank, scope, kind, block))
                .transpose()
        };
        Ok(Self {
            gate,
            up,
            down,
            gate_scale,
            up_scale,
            tier_gate: if gate.is_some() {
                part(RoutedTensor::Gate)?
            } else {
                None
            },
            tier_up: part(RoutedTensor::Up)?,
            tier_down: part(RoutedTensor::Down)?,
        })
    }

}
impl<W:workload::TemplateView> ExpertInputs<'_,W> {
    fn bind_down<T: workload::TemplateView>(
        &self,
        nodes: &mut Vec<BoundNodeArgs>,
        scratch: &RoutedScratch<T>,
        stage: &compiled_ops::GeneralRoutedStageNodes,
        site_signal: Option<SiteSignal>,
        norm: Option<(&Tensor, f32)>,
        base: &T,
        out: &T,
    ) {
        let product = scratch
            .rotated_product
            .as_ref()
            .or(scratch.expert_product.as_ref())
            .expect("decode scratch");
        let mut combine = TemplateArgBuilder::with_capacity(8);
        combine.push_view("base", base, false);
        if let Some(project) = stage.project {
            let published = if norm.is_some() {
                scratch.published.as_ref().expect("expert norm projection")
            } else {
                scratch
                    .site
                    .as_ref()
                    .and_then(|s| s.published.as_ref())
                    .expect("CPU site projection scratch")
            };
            let mut down = TemplateArgBuilder::with_capacity(7);
            if self.tier_down.is_none() {
                down.push_dim("TR", 0);
            }
            down.push_view("product", product, false);
            scratch.push_expert_sources(&mut down, "initial_sources");
            scratch.push_expert_sources(&mut down, "sources");
            down.push_view("expert_down", self.down, false);
            down.push_opt_view("tier_down", self.tier_down, false);
            down.push_view("published", published, true);
            bind_node_args(nodes, project, down);
            combine.push_view("published", published, false);
            if let Some((weight, eps)) = norm {
                assert!(
                    site_signal.is_none(),
                    "invariant violated: supports_cpu_site forbids CPU site alongside expert_output_norm"
                );
                combine.push_dim("S", self.down.extents()[0]);
                combine.push_dim("TR", self.tier_down.map_or(0, |t| t.extents()[0]));
                combine.push_view("routes", scratch.expert_routes(), false);
                scratch.push_expert_sources(&mut combine, "sources");
                combine.push_view("weights", &scratch.scores, false);
                combine.push_view("norm", weight, false);
                combine.push_scalar_f32("eps", eps);
            } else {
                combine.push_view("weights", &scratch.scores, false);
                site_signal.expect("CPU site request").bind(&mut combine);
            }
        } else {
            if self.tier_down.is_none() {
                combine.push_dim("TR", 0);
            }
            combine.push_view("product", product, false);
            scratch.push_expert_sources(&mut combine, "sources");
            combine.push_view("weights", &scratch.scores, false);
            combine.push_view("expert_down", self.down, false);
            combine.push_opt_view("tier_down", self.tier_down, false);
        }
        combine.push_view("out", out, true);
        bind_node_args(nodes, stage.combine, combine);
    }

    fn bind_expansion<T: workload::TemplateView>(
        &self,
        nodes: &mut Vec<BoundNodeArgs>,
        scratch: &RoutedScratch<T>,
        key: RoutedScratchShape,
        node: StepNodeId,
    ) {
        let mut enc = TemplateArgBuilder::with_capacity(12);
        enc.push_dim("E", key.experts);
        if self.tier_up.is_none() {
            enc.push_dim("TR", 0);
        }
        enc.push_view("normalized", scratch.expert_input(), false);
        enc.push_view("routes", scratch.expert_routes(), false);
        scratch.push_expert_sources(&mut enc, "sources");
        if let Some(gate) = self.gate {
            enc.push_view("expert_gate", gate, false);
        }
        enc.push_view("expert_up", self.up, false);
        if self.gate.is_some() {
            enc.push_opt_view("tier_gate", self.tier_gate, false);
        }
        enc.push_opt_view("tier_up", self.tier_up, false);
        if self.gate.is_some() {
            enc.push_opt_view("gate_scale", self.gate_scale, false);
        }
        enc.push_opt_view("up_scale", self.up_scale, false);
        enc.push_view(
            "product",
            scratch.expert_product.as_ref().expect("decode scratch"),
            true,
        );
        bind_node_args(nodes, node, enc);
    }

    fn bind_group<T: workload::TemplateView>(
        &self,
        nodes: &mut Vec<BoundNodeArgs>,
        scratch: &RoutedScratch<T>,
        key: RoutedScratchShape,
        group: StepNodeId,
        experts: StepNodeId,
        basis: Option<RoutedInputBasis>,
    ) {
        let pre = scratch.prefill.as_ref().expect("grouped expert scratch");
        let mut enc = TemplateArgBuilder::with_capacity(8);
        enc.push_scalar_u32("first", 0);
        enc.push_scalar_u32("active_rows", scratch.routes.extents()[0] as u32);
        enc.push_view("routes", scratch.expert_routes(), false);
        enc.push_view("counts", &pre.counts, true);
        enc.push_view("order", &pre.order, true);
        enc.push_view("inverse", &pre.inverse, true);
        enc.push_view("blocks", &pre.blocks, true);
        enc.push_view("used", &pre.used, true);
        bind_node_args(nodes, group, enc);

        let mut enc = TemplateArgBuilder::with_capacity(15);
        if !key.streamed {
            enc.push_dim("R", 0);
        }
        enc.push_view("normalized", scratch.expert_input(), false);
        enc.push_view("order", &pre.order, false);
        enc.push_view("blocks", &pre.blocks, false);
        enc.push_view("used", &pre.used, false);
        enc.push_view("placement", &pre.placement, false);
        if let Some(gate) = self.gate {
            enc.push_view("expert_gate", self.tier_gate.unwrap_or(gate), false);
        }
        enc.push_view("expert_up", self.tier_up.unwrap_or(self.up), false);
        enc.push_view("expert_down", self.tier_down.unwrap_or(self.down), false);
        if let Some(gate) = self.gate {
            enc.push_opt_view("records_gate", key.streamed.then_some(gate), false);
        }
        enc.push_opt_view("records_up", key.streamed.then_some(self.up), false);
        enc.push_opt_view("records_down", key.streamed.then_some(self.down), false);
        if self.gate.is_some() {
            enc.push_opt_view("gate_scale", self.gate_scale, false);
        }
        enc.push_opt_view("up_scale", self.up_scale, false);
        if self.gate.is_none() {
            let (seed, layer) = match basis {
                Some(RoutedInputBasis::Rht256 { seed, layer }) => (seed, layer),
                None => (0, 0),
            };
            enc.push_scalar_u64("rht_seed", seed);
            enc.push_scalar_u32("rht_layer", layer);
        }
        enc.push_view("out", &pre.expert_output, true);
        bind_node_args(nodes, experts, enc);
    }
}

fn has_sublayer_norm(input: &InputNorm) -> bool {
    matches!(input, InputNorm::Rms(_) | InputNorm::BlockAttention(_))
        || matches!(input, InputNorm::HyperConnectionMix(mix) if mix.norm.is_some())
}

fn readout_norm(exit: &ExitNorm) -> Result<Option<f32>, StepGraphError> {
    match exit {
        ExitNorm::Rms(norm) | ExitNorm::BlockAttention { norm, .. } => Ok(Some(norm.epsilon as f32)),
        ExitNorm::HyperConnectionHead(head) => Ok(head.norm.as_ref().map(|norm| norm.epsilon as f32)),
        ExitNorm::Layer(_) => Err(StepGraphError::DispatchFailed(
            "readout requires layer normalization, which the RMS readout cannot implement".into(),
        )),
    }
}

fn input_norm_eps(input: &InputNorm) -> f32 {
    match input {
        InputNorm::Rms(rms) => rms.epsilon as f32,
        InputNorm::RmsUnweighted(u) => u.epsilon as f32,
        InputNorm::BlockAttention(input) => input.norm.epsilon() as f32,
        InputNorm::HyperConnectionMix(hc) => match &hc.site {
            magnitude_family_contracts::HyperConnectionWeights::LowRankGated(s) => {
                s.norm.epsilon as f32
            }
            magnitude_family_contracts::HyperConnectionWeights::Sinkhorn(_) => {
                hc.norm.as_ref().expect("admitted Sinkhorn input norm").epsilon as f32
            }
        },
        _ => 1e-6,
    }
}

fn output_norm_eps(output: &OutputForm) -> f32 {
    match output {
        OutputForm::PostNorm(rms) => rms.epsilon as f32,
        OutputForm::GatedPostNorm { norm, .. } => norm.epsilon as f32,
        OutputForm::ScaledPostNorm { norm, .. } => norm.epsilon as f32,
        _ => 1e-6,
    }
}

impl StepLaunchMetadata {
    /// Pack all per-step metadata from a validated [`TargetLaunchCore`].
    pub fn pack(launch: &TargetLaunchCore) -> Self {
        let upload = launch.batch().upload();
        let row_class = RowClass::from_launch_class(upload.class);
        let plan_key = StepPlanKey::from_launch_class(upload.class);

        let tokens = match launch.tokens() {
            TargetTokens::Host(_) => TokenInput::Host(upload.tokens.to_vec()),
            TargetTokens::Selected {
                selected, guesses, ..
            } => TokenInput::DeviceSelected {
                selected: selected.clone(),
                guesses: guesses.clone(),
            },
        };

        let positions = upload.coordinates.to_vec();
        let row_slots = upload.row_slots.to_vec();
        let slot_segments = upload.segments[..upload.actual_slots].to_vec();

        let mut history_domains = Vec::with_capacity(upload.histories.len());
        for (domain_index, tables) in upload.histories.iter().enumerate() {
            let mut domain = DomainTablePack::with_capacity(domain_index, tables.visible.len());
            for (row_idx, ranges) in tables.visible.iter().enumerate() {
                domain.push_row(tables.destinations[row_idx], ranges, tables.fresh[row_idx]);
            }
            history_domains.push(domain);
        }

        let mut recurrent_banks = Vec::with_capacity(upload.actual_slots);
        for slot_index in 0..upload.actual_slots {
            recurrent_banks.push(RecurrentBankStep {
                slot_index,
                bank: upload.bank[slot_index],
                previous_tape: upload.previous_tape[slot_index],
                following_bank: upload.following_bank[slot_index],
                stop: upload.stop[slot_index],
            });
        }

        let readout = ReadoutSelection {
            demand: upload.class.demand(),
            out_rows: upload.out_rows.to_vec(),
            feature_rows: Vec::new(),
            select_rows: upload.select_rows.to_vec(),
            draws: upload.draws.to_vec(),
            shaping: upload.shaping.to_vec(),
            history: upload.history.to_vec(),
            mask_rows: upload.mask_rows.to_vec(),
            masks: upload.masks.to_vec(),
            mask_words: upload.mask_words,
            mask_count: upload.mask_count,
        };

        Self {
            plan_key,
            row_class,
            actual_rows: upload.actual_rows,
            actual_slots: upload.actual_slots,
            tokens,
            positions,
            row_slots,
            slot_segments,
            history_domains,
            recurrent_banks,
            readout,
        }
    }
}

impl BoundStepTemplate {
    /// Build a bind-once [`BoundStepTemplate`] binding static weights/tables/
    /// arenas/scratch buffers and static scalar arguments directly onto the
    /// already-formed regions in `fused_plan` (ZERO redundant singleton catalog
    /// lookups or discarded `FormedCompiledKernel`s).
    #[allow(clippy::too_many_arguments, unused_variables)]
    pub(crate) fn build(
        layout: &StepGraphLayout,
        decoder: &Decoder,
        plan: &TargetProgramPlan,
        precision: &PrecisionContract,
        has_mask: bool,
        weights: &TargetWeights,
        expert_bank: Option<&Arc<crate::experts::ExpertBank>>,
        per_layer: Option<&crate::resident_weights::ResidentPerLayer>,
        state: &StateBindings,
        state_identity: StateBackingIdentity,
        cached_state_generation: Option<u64>,
        kv_index: &KvPlaneIndex,
        rotary: &[Option<RotaryBuffers>],
        ngram_tables: &[Option<NGramBuffers>],
        ngram_arenas: &[Option<NGramArenaViews>],
        indexer_planes: &[Option<SelectionPlanes>],
        scratch: &StepScratchBuffers,
        fused_plan: &FusedStepPlan,
    ) -> Result<Self, StepGraphError> {
        let mut nodes: Vec<BoundNodeArgs> =
            Vec::with_capacity(layout.blocks.len().saturating_mul(10) + 16);
        let mut live_placements: Vec<LiveBankPlacement> = Vec::new();
        let mut live_ring_signals: Vec<LiveRingSignal> = Vec::new();
        // Shared host-mapped (`Contract::Shared`) `FileLanding` payload planes
        // reused across all streamed layers with identical `(elements, dims)` in
        // this step template (cutting staging memory by 40x-128x AND avoiding
        // CUDA/Vulkan compute-stream deadlocks when host stages behind spinning
        // `routed_land`).
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        struct SharedStagingKey {
            sg: Option<Element>,
            su: Element,
            sd: Element,
            f_dim: u64,
            h_dim: u64,
            land_v: u64,
            land_l: u64,
            rows: usize,
            selected: u64,
        }
        let mut shared_file_landing_planes: HashMap<
            SharedStagingKey,
            crate::experts::transport::FileLandingPlanes,
        > = HashMap::new();
        let mut get_or_alloc_file_landing_planes =
            |bank: &Arc<crate::experts::ExpertBank>,
             scope: WeightScope,
             block_idx: usize,
             f_dim: u64,
             h_dim: u64,
             land_v: u64,
             land_l: u64,
             selected: u64|
             -> Result<crate::experts::transport::FileLandingPlanes, StepGraphError> {
                let (_, bank_layer) = bank.plan().feed_forward(scope).ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "block {block_idx} routed_land missing bank plan layer for {scope:?}"
                    ))
                })?;
                let sg_elem = bank_layer.resident.gate.as_ref().map(|w| w.source);
                let su_elem = bank_layer.resident.up.source;
                let sd_elem = bank_layer.resident.down.source;
                let key = SharedStagingKey {
                    sg: sg_elem,
                    su: su_elem,
                    sd: sd_elem,
                    f_dim,
                    h_dim,
                    land_v,
                    land_l,
                    rows: scratch.rows,
                    selected,
                };
                if let Some(existing) = shared_file_landing_planes.get(&key) {
                    return Ok(existing.clone());
                }
                let staging_gate = if let Some(sg) = sg_elem {
                    Some(
                        Tensor::shared(&scratch.charges, sg, &[land_v, f_dim, h_dim]).map_err(
                            |e| {
                                StepGraphError::DispatchFailed(format!(
                                    "allocate shared routed_land staging_gate: {e}"
                                ))
                            },
                        )?,
                    )
                } else {
                    None
                };
                let staging_up =
                    Tensor::shared(&scratch.charges, su_elem, &[land_v, f_dim, h_dim]).map_err(
                        |e| {
                            StepGraphError::DispatchFailed(format!(
                                "allocate shared routed_land staging_up: {e}"
                            ))
                        },
                    )?;
                let staging_down =
                    Tensor::shared(&scratch.charges, sd_elem, &[land_v, h_dim, f_dim]).map_err(
                        |e| {
                            StepGraphError::DispatchFailed(format!(
                                "allocate shared routed_land staging_down: {e}"
                            ))
                        },
                    )?;
                let meta_init = vec![-1i32; (land_l as usize) * 2];
                let meta_bytes: Vec<u8> =
                    meta_init.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut landing_meta = Tensor::shared(&scratch.charges, Element::i32(), &[land_l, 2])
                    .map_err(|e| {
                        StepGraphError::DispatchFailed(format!(
                            "allocate shared routed_land landing_meta: {e}"
                        ))
                    })?;
                landing_meta.write_from_host(&meta_bytes).map_err(|e| {
                    StepGraphError::DispatchFailed(format!(
                        "init shared routed_land landing_meta: {e}"
                    ))
                })?;
                let slots_init = vec![-1i32; scratch.rows * (selected as usize)];
                let slots_bytes: Vec<u8> =
                    slots_init.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut landed_slots = Tensor::shared(
                    &scratch.charges,
                    Element::i32(),
                    &[scratch.rows as u64, selected],
                )
                .map_err(|e| {
                    StepGraphError::DispatchFailed(format!(
                        "allocate shared routed_land landed_slots: {e}"
                    ))
                })?;
                landed_slots.write_from_host(&slots_bytes).map_err(|e| {
                    StepGraphError::DispatchFailed(format!(
                        "init shared routed_land landed_slots: {e}"
                    ))
                })?;
                let planes = crate::experts::transport::FileLandingPlanes {
                    staging_gate,
                    staging_up,
                    staging_down,
                    landing_meta,
                    landed_slots,
                };
                shared_file_landing_planes.insert(key, planes.clone());
                Ok(planes)
            };

        // A streamed selector and its landing share one lease. Grouping must
        // consume the slots the landing published, even on a cold first step.
        let mut bind_router = |nodes: &mut Vec<BoundNodeArgs>,
                               block: usize,
                               scope: WeightScope,
                               route: StepNodeId,
                               dispatch: compiled_ops::RouteDispatch,
                               experts: u64,
                               key: RoutedScratchShape,
                               r: &RoutedScratch,
                               weights: &ExpertInputs<'_>,
                               mut enc: TemplateArgBuilder,
                               eps: f32,
                               general: Option<(f32, f32)>|
         -> Result<Option<SiteSignal>, StepGraphError> {
            use compiled_ops::RouteDispatch;
            let mut site_signal = None;
            let (start, end) = layout.owned_experts.unwrap_or((0, experts));
            let sources = r.sources.as_ref();
            let probe = scratch.router_probes.get(block);
            let mut pending = Vec::new();
            match dispatch {
                RouteDispatch::Direct => {}
                RouteDispatch::Owned(node) => {
                    workload::routed::bind_owned(&mut pending,node,experts,key,r,start,end);
                }
                RouteDispatch::Streamed { land, after } => {
                    let bank = expert_bank.expect("streamed weights require bank");
                    let sources = sources.expect("streamed choices");
                    let file_ring = bank.stream_rings().ring(crate::experts::stream_ring::RingKind::FileLanding);
                    seismic::kernel::ensure_ring_header_buffer(&file_ring, &scratch.charges)
                        .map_err(StepGraphError::DispatchFailed)?;
                    let slots = weights.up.extents()[0];
                    let tier = weights.tier_down.map(|t| t.extents()[0]);
                    let placement = register_live_bank_placement_1d(
                        &mut live_placements, bank, scope, experts, slots, tier,
                        (tier.is_some() && scratch.rows == 1 && layout.owned_experts.is_none()
                            && !matches!(after, compiled_ops::AfterLanding::Site(_)))
                            .then_some(live_ring_signals.len()),
                        &scratch.charges,
                    )?;
                    let selected = key.selected;
                    let capacity = workload::routed::capacity(scratch.rows, selected, start, end);
                    let planes = get_or_alloc_file_landing_planes(
                        bank, scope, block, key.features, weights.up.extents()[2],
                        capacity, capacity, selected,
                    )?;
                    let signal = live_ring_signals.len();
                    live_ring_signals.push(LiveRingSignal::for_file(
                        file_ring.clone(), Arc::clone(bank), scope, planes, r.routes.clone(), sources.clone(),
                    ));
                    let copy = workload::routed::landing(&mut enc, r, weights, key, start, end,
                        capacity, file_ring.record_count(), general.is_some(),
                        probe.and_then(|p| p.forced_routes.as_ref()), &placement, Some(signal));
                    enc.push_ring("file_ring", file_ring);
                    enc.push_dynamic_ring_slot("slot", signal);
                    enc.push_scalar_u32("lane", 0);
                    enc.push_dynamic_ring_epoch("epoch", signal);

                    bind_node_args(&mut pending, land, copy);

                    if let compiled_ops::AfterLanding::Site(node) = after {
                        let host = r.site.as_ref().expect("admitted site planes");
                        let ring = bank.stream_rings().ring(crate::experts::stream_ring::RingKind::CpuSite);
                        seismic::kernel::ensure_ring_header_buffer(&ring, &scratch.charges)
                            .map_err(StepGraphError::DispatchFailed)?;
                        let request = live_ring_signals.len();
                        live_ring_signals.push(LiveRingSignal::for_site(
                            ring.clone(), Arc::clone(bank), scope, host.rows.clone(),
                            host.assignments.clone(), host.routes.clone(), host.scores.clone(),
                            host.output.clone(),
                        )?);
                        let mut site_args = workload::routed::site(r, weights, experts, ring.record_count(),
                            bank.site_policy(scope).map_err(StepGraphError::DispatchFailed)?);
                        site_args.push_ring("site_ring", ring);
                        site_args.push_dynamic_ring_slot("slot", request);
                        site_args.push_scalar_u32("lane", 0);
                        site_args.push_dynamic_ring_epoch("epoch", request);
                        bind_node_args(&mut pending, node, site_args);
                        site_signal = Some(SiteSignal::Live(request));
                    }

                    if let compiled_ops::AfterLanding::Group(group_node) = after {
                        let group = workload::routed::group(r, weights);
                        bind_node_args(&mut pending, group_node, group);
                    }
                }
            }
            // The selector always publishes its own choices, even during a
            // forced replay. Only its consumers see the forced inputs.
            let original = &scratch.routed[&key];
            let capture = probe.and_then(|p| p.capture.as_ref());
            let routes = capture.map_or(&original.routes, |c| &c.routes);
            let scores = capture.map_or(&original.scores, |c| &c.scores);
            workload::routed::publish(nodes, route, dispatch, key, r, enc, eps, general, routes, scores);
            nodes.extend(pending);
            Ok(site_signal)
        };

        // Ping-pong residual stream (`hidden_a` <-> `hidden_b`) so no kernel
        // ever aliases its own read and write tensor.
        let mut hidden_is_a;
        let mut streams_is_a = true;
        let active_hidden = |is_a: bool| -> &Tensor {
            if is_a {
                &scratch.hidden_a
            } else {
                &scratch.hidden_b
            }
        };
        let active_hidden_3d = |is_a: bool| -> &Tensor {
            if is_a {
                &scratch.hidden_a_3d
            } else {
                &scratch.hidden_b_3d
            }
        };
        // -------------------------------------------------------------------
        // 1. Entry stage (`embedding_rows` + optional weighted entry RMS norm)
        // -------------------------------------------------------------------
        {
            hidden_is_a = workload::bind_entry(&mut nodes, layout, decoder, weights, scratch)?;

            hidden_is_a = workload::block_attention::bind_enter(
                &mut nodes,layout,decoder,weights,scratch,hidden_is_a,
            )?;
            workload::extras::entry(&mut nodes,layout,decoder,scratch,per_layer)?;
        }

        // -------------------------------------------------------------------
        // 2. Per-block stages (`0..N`)
        // -------------------------------------------------------------------
        use workload::streams::{self, Site};
        let mut stream_state = streams::StreamState::default();
        for (block_idx, (block_nodes, block_slot)) in
            layout.blocks.iter().zip(plan.blocks().iter()).enumerate()
        {
            let has_streams = block_slot.block_streams().is_some();
            streams::mix(
                &mut nodes, layout, decoder, plan, weights, scratch, block_idx, Site::Mixer,
                hidden_is_a, streams_is_a, &mut stream_state,
            )?;

            // 2a. Mixer stage
            match (block_nodes.mixer, block_slot.mixer()) {
                (MixerStageNodes::BlockAttention(_), MixerProgramSlot::Attention(_)) => {
                    hidden_is_a = workload::block_attention::bind(
                        &mut nodes, layout, decoder, plan, weights, scratch, block_idx, hidden_is_a,
                        workload::StateSource::Live { state, kv_index, rotary, indexer_planes },
                    )?;
                }
                (MixerStageNodes::ShortConv(_), MixerProgramSlot::ShortConv(_)) => {
                    hidden_is_a = workload::short_conv::bind(
                        &mut nodes, layout, decoder, plan, weights, scratch,
                        block_idx, hidden_is_a,
                        workload::StateSource::Live { state, kv_index, rotary, indexer_planes },
                    )?;
                }

                (MixerStageNodes::Attention(_), MixerProgramSlot::Attention(_)) => {
                    hidden_is_a = workload::attention::bind(
                        &mut nodes, layout, decoder, plan, weights, scratch,
                        block_idx, hidden_is_a,
                        workload::StateSource::Live { state, kv_index, rotary, indexer_planes },
                    )?;
                }

                (MixerStageNodes::Recurrent(_), MixerProgramSlot::Recurrent(_)) => {
                    hidden_is_a = workload::gated_delta::bind(
                        &mut nodes, layout, decoder, plan, weights, scratch,
                        block_idx, hidden_is_a,
                        workload::StateSource::Live { state, kv_index, rotary, indexer_planes },
                    )?;
                }

                (MixerStageNodes::StateSpace(_), MixerProgramSlot::StateSpace(_)) => {
                    hidden_is_a = workload::state_space::bind(
                        &mut nodes, layout, decoder, plan, weights, scratch,
                        block_idx, hidden_is_a,
                        workload::StateSource::Live { state, kv_index, rotary, indexer_planes },
                    )?;
                }

                _ => {
                    return Err(StepGraphError::DispatchFailed(format!(
                        "block {block_idx} mixer stage/plan mismatch"
                    )));
                }
            }

            streams_is_a = streams::join(
                &mut nodes, layout, scratch, block_idx, Site::Mixer, hidden_is_a, streams_is_a,
            )?;
            streams::mix(
                &mut nodes, layout, decoder, plan, weights, scratch, block_idx, Site::FeedForward,
                hidden_is_a, streams_is_a, &mut stream_state,
            )?;

            let probe = scratch.router_probes.get(block_idx);
            if let Some(probe) = probe {
                probe.bind_input(&mut nodes, block_nodes.router_probe, active_hidden(hidden_is_a));
            }

            // 2b. Optional feed-forward stage
            match (block_nodes.ffn, block_slot.feed_forward()) {
                (None, None) => {}
                (
                    Some(FfnStageNodes::Dense(ffn_nodes)),
                    Some(FeedForwardProgramSlot::Dense(binding)),
                ) => {
                    (hidden_is_a, streams_is_a) = workload::bind_dense(
                        &mut nodes, layout, decoder, weights, scratch, block_idx,
                        ffn_nodes, binding, has_streams, hidden_is_a, streams_is_a,
                    )?;
                }
                (Some(FfnStageNodes::Routed(_)), Some(FeedForwardProgramSlot::Routed(_)))
                | (Some(FfnStageNodes::GeneralRouted(_)), Some(FeedForwardProgramSlot::GeneralRouted(_)))
                | (Some(FfnStageNodes::Parallel(_)), Some(FeedForwardProgramSlot::Parallel(_))) => {
                    let replay = probe.map(|p| {
                        let key = RoutedScratchShape::for_block(block_slot).expect("routed block");
                        p.choices(&scratch.routed[&key])
                    });
                    (hidden_is_a, streams_is_a) = workload::routed::bind(
                        &mut nodes, layout, decoder, plan, weights, scratch, block_idx,
                        hidden_is_a, streams_is_a, workload::routed::stack(block_idx, block_slot, Some(weights), expert_bank)?, replay.as_ref(), &mut bind_router,
                    )?;
                }
                _ => {
                    return Err(StepGraphError::DispatchFailed(format!(
                        "block {block_idx} FFN stage/plan mismatch"
                    )));
                }
            }

            streams_is_a = streams::join(
                &mut nodes, layout, scratch, block_idx, Site::FeedForward, hidden_is_a, streams_is_a,
            )?;

            if matches!(block_nodes.mixer, MixerStageNodes::BlockAttention(_)) {
                hidden_is_a = workload::block_attention::bind_ffn_post(
                    &mut nodes, layout, decoder, plan, weights, scratch, block_idx, hidden_is_a,
                    workload::StateSource::Live { state, kv_index, rotary, indexer_planes },
                )?;
            }
            hidden_is_a = workload::extras::per_layer(
                &mut nodes, layout, decoder, plan, weights, scratch, block_idx, hidden_is_a,
            )?;
            if block_nodes.ngram.is_some() {
                streams_is_a = workload::extras::ngram(
                    &mut nodes, layout, decoder, plan, weights, scratch, block_idx, streams_is_a,
                    ngram_tables, ngram_arenas, state.recurrent_slab_banks, Some(&scratch.charges),
                )?;
            }
        }

        // -------------------------------------------------------------------
        // 3. Optional Exit HyperConnection Collapse + Readout & Sample stage
        // -------------------------------------------------------------------
        streams::exit(
            &mut nodes, layout, decoder, plan, weights, scratch, hidden_is_a, streams_is_a, &stream_state,
        )?;

        hidden_is_a = workload::block_attention::bind_exit(
            &mut nodes, layout, decoder, weights, scratch, hidden_is_a,
        )?;
        workload::bind_readout(
            &mut nodes, layout, decoder, plan, has_mask, weights, scratch,
            active_hidden_3d(hidden_is_a),
            scratch.streams.as_ref().map(|st| if streams_is_a {
                &st.streams_a_3d
            } else {
                &st.streams_b_3d
            }),
        )?;

        let reductions = bind_rank_reductions(layout, plan, scratch, fused_plan, &mut nodes)?;
        let fused_nodes = fuse_bound_nodes_with_regions(nodes, fused_plan)?;
        let mut dynamic_slots: Vec<DynamicTensorSlot> = Vec::new();
        let mut max_node_id = 0usize;
        for node_tpl in &fused_nodes {
            max_node_id = max_node_id.max(node_tpl.node.0 as usize);
            for arg in &node_tpl.args {
                if let BoundArgTemplate::DynamicTensor { slot, .. } = arg {
                    if !dynamic_slots.contains(slot) {
                        dynamic_slots.push(*slot);
                    }
                }
            }
        }
        let mut node_formed_lookup = vec![None; max_node_id.saturating_add(1)];
        for (idx, node_tpl) in fused_nodes.iter().enumerate() {
            node_formed_lookup[node_tpl.node.0 as usize] = Some(idx);
        }

        Ok(Self {
            state_identity,
            cached_state_generation,
            dispatch_rows: scratch.rows,
            live_placements,
            live_ring_signals,
            nodes: fused_nodes,
            reductions,
            dynamic_slots,
            node_formed_lookup,
            warm_snapshots: Vec::new(),
        })
    }
}

// ---------------------------------------------------------------------------
// Option C Region Step-Graph Specs & Bound Template Merger
// ---------------------------------------------------------------------------

/// Merge per-operator [`BoundNodeArgs`] into one [`BoundNodeTemplate`] per
/// partitioned [`seismic::kernel::FormedRegionNode`] using each region's
/// [`seismic::kernel::DispatchLayout`] region bindings ([`seismic::kernel::DispatchRegionBindings`]).
///
/// Singleton 1-entry regions and fused multi-entry regions pass through the exact
/// same single-authority path, directly reusing `region.formed` with ZERO
/// redundant singleton catalog lookups or discarded formations.
fn fuse_bound_nodes_with_regions(
    unfused_nodes: Vec<BoundNodeArgs>,
    fused_plan: &FusedStepPlan,
) -> Result<Vec<BoundNodeTemplate>, StepGraphError> {
    let by_orig_id: HashMap<StepNodeId, BoundNodeArgs> = unfused_nodes
        .into_iter()
        .map(|n| (n.node, n))
        .collect();

    let mut fused_nodes = Vec::with_capacity(fused_plan.region_plan().regions.len());
    for region in &fused_plan.region_plan().regions {
        let group = &fused_plan.region_plan().partition_plan().regions[region.region_idx];
        let region_step_node = fused_plan.region_step_nodes()[region.region_idx];
        let mut entry_arg_maps: Vec<HashMap<&'static str, &BoundArgTemplate>> =
            Vec::with_capacity(group.node_indices.len());
        for &orig_idx in &group.node_indices {
            let orig_id = StepNodeId(orig_idx as u32);
            let orig_tpl = by_orig_id.get(&orig_id).ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "missing bound template for original node {orig_id:?} in region {}",
                    region.region_idx
                ))
            })?;
            let map: HashMap<&'static str, &BoundArgTemplate> = orig_tpl
                .args
                .iter()
                .map(|a| (a.arg_name(), a))
                .collect();
            entry_arg_maps.push(map);
        }

        let bindings = &region.formed.prepared().dispatch_layout().region_bindings;
        let merged_args = merge_region_args(region.region_idx, bindings, &entry_arg_maps)?;
        fused_nodes.push(BoundNodeTemplate {
            node: region_step_node,
            formed: Arc::clone(&region.formed),
            args: merged_args,
        });
    }

    Ok(fused_nodes)
}

fn merge_region_args(
    region_idx: usize,
    bindings: &seismic::kernel::DispatchRegionBindings,
    entry_arg_maps: &[HashMap<&'static str, &BoundArgTemplate>],
) -> Result<Vec<BoundArgTemplate>, StepGraphError> {
    let mut merged_args = Vec::with_capacity(
        bindings.external_ports.len()
            + bindings.scalar_params.len()
            + bindings.explicit_dims.len(),
    );

    for ext in &bindings.external_ports {
        let orig_arg = entry_arg_maps[ext.local_idx]
            .get(ext.orig_port_name.as_str())
            .copied()
            .ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "region {} missing external port `{}` (orig `{}` on local entry {})",
                    region_idx, ext.external_name, ext.orig_port_name, ext.local_idx
                ))
            })?;
        let interned = intern_region_param_name(&ext.external_name);
        merged_args.push(orig_arg.clone_with_name(interned));
    }

    for sp in &bindings.scalar_params {
        let orig_arg = entry_arg_maps[sp.local_idx]
            .get(sp.orig_param_name.as_str())
            .copied()
            .ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "region {} missing scalar param `{}` (orig `{}` on local entry {})",
                    region_idx, sp.region_param_name, sp.orig_param_name, sp.local_idx
                ))
            })?;
        let interned = intern_region_param_name(&sp.region_param_name);
        merged_args.push(orig_arg.clone_with_name(interned));
    }

    for dim in &bindings.explicit_dims {
        let interned = intern_region_param_name(&dim.region_dim_name);
        match &dim.source {
            DispatchDimSource::ExplicitArg {
                local_idx,
                orig_dim_name,
            } => {
                let orig_arg = entry_arg_maps[*local_idx]
                    .get(orig_dim_name.as_str())
                    .copied()
                    .ok_or_else(|| {
                        StepGraphError::DispatchFailed(format!(
                            "region {} missing explicit dim `{}` (orig `{}` on local entry {})",
                            region_idx, dim.region_dim_name, orig_dim_name, local_idx
                        ))
                    })?;
                merged_args.push(orig_arg.clone_with_name(interned));
            }
            DispatchDimSource::FromTensorExtent {
                local_idx,
                orig_port_name,
                ..
            } => {
                let orig_arg = entry_arg_maps[*local_idx]
                    .get(orig_port_name.as_str())
                    .copied()
                    .ok_or_else(|| {
                        StepGraphError::DispatchFailed(format!(
                            "region {} missing tensor port `{}` to derive dim `{}`",
                            region_idx, orig_port_name, dim.region_dim_name
                        ))
                    })?;
                let shape = orig_arg.tensor_shape().ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "region {region_idx} cannot derive {} from {orig_port_name}", dim.region_dim_name
                    ))
                })?;
                let value = dim.source.project_extent(shape).map_err(|error| {
                    StepGraphError::DispatchFailed(format!(
                        "region {region_idx} entry {local_idx} dimension {}: {error}", dim.region_dim_name
                    ))
                })?;
                merged_args.push(BoundArgTemplate::StaticDim {
                    name: interned,
                    value,
                });
            }
        }
    }

    Ok(merged_args)
}

/// Source-level operator specs and elidable wires in StepNodeId order.
pub(crate) struct TargetRegionSpecs {
    pub entry_specs: Vec<RegionEntrySourceSpec>,
    pub wire_to_scratch_slot: HashMap<RegionValueId, ScratchSlotId>,
    pub elidable_wire_tags: HashMap<RegionValueId, ElidableWireTag>,
}

impl TargetRegionSpecs {
    /// Remove any [`ScratchSlotId`] from `wire_to_scratch_slot` that is read or
    /// written in `graph` by a node whose `port_wires` do not cover that slot
    /// (for example, attention layers sharing `qkv` alongside fused `gated_delta`
    /// layers). Prevents `fully_elided_backings` from stripping hazard and
    /// write-coverage tracking for slots still live in other layers.
    pub(crate) fn filter_externally_used_scratch_slots(
        &mut self,
        graph: &seismic::kernel::ComposedStepGraph,
    ) {
        if self.wire_to_scratch_slot.is_empty() {
            return;
        }
        let mut externally_used: HashSet<ScratchSlotId> = HashSet::new();
        for (idx, node) in graph.nodes().iter().enumerate() {
            let covered = self.entry_specs.get(idx).map(|spec| &spec.port_wires);
            let is_covered = |slot: ScratchSlotId| -> bool {
                covered.is_some_and(|wires| {
                    wires.iter().any(|(_, wire)| match wire {
                        RegionPortWire::Intermediate { value_id, .. } => {
                            self.wire_to_scratch_slot.get(value_id) == Some(&slot)
                        }
                        _ => false,
                    })
                })
            };
            match &node.kind {
                seismic::kernel::StepNodeKind::KernelLaunch {
                    scratch_reads,
                    scratch_writes,
                    ..
                } => {
                    for &slot in scratch_reads {
                        if !is_covered(slot) {
                            externally_used.insert(slot);
                        }
                    }
                    for w in scratch_writes {
                        if !is_covered(w.slot) {
                            externally_used.insert(w.slot);
                        }
                    }
                }
                seismic::kernel::StepNodeKind::Collective {
                    src_scratch,
                    dst_scratch,
                    ..
                } => {
                    if let Some(slot) = *src_scratch {
                        if !is_covered(slot) {
                            externally_used.insert(slot);
                        }
                    }
                    if let Some(slot) = *dst_scratch {
                        if !is_covered(slot) {
                            externally_used.insert(slot);
                        }
                    }
                }
                seismic::kernel::StepNodeKind::Transfer {
                    src_scratch,
                    dst_scratch,
                    ..
                } => {
                    if let Some(ep) = *src_scratch {
                        if !is_covered(ep.slot) {
                            externally_used.insert(ep.slot);
                        }
                    }
                    if let Some(ep) = *dst_scratch {
                        if !is_covered(ep.slot) {
                            externally_used.insert(ep.slot);
                        }
                    }
                }
                _ => {}
            }
        }
        if !externally_used.is_empty() {
            self.wire_to_scratch_slot
                .retain(|_, slot| !externally_used.contains(slot));
        }
    }
}

/// Warm-up may collect isolated fixture inputs. Quotes and serving allocate
/// no callbacks or additional copies of the typed inputs.
#[derive(Default)]
pub(crate) struct RegionEntries<'a> {
    diagnostics: Option<std::cell::RefCell<&'a mut crate::native::DiagnosticSpecs>>,
}

impl RegionEntries<'_> {
    /// Construct a [`RegionEntrySourceSpec`] whose [`OpBarrierFlags`] are
    /// mechanically derived from the entry's declared Seismic IR effects and
    /// `port_wires` (zero manual `singleton_barrier()` stamping).
    pub(crate) fn bound_entry<E: KernelEntry>(
        &self,
        spec: &E::Spec,
        port_wires: Vec<(String, RegionPortWire)>,
    ) -> RegionEntrySourceSpec
    where
        E::Spec: 'static,
    {
        let barrier_flags = derive_entry_barrier_flags(
            E::SOURCE_MODULE,
            E::ENTRY_NAME,
            &port_wires,
        );
        self.entry::<E>(spec, port_wires, barrier_flags)
    }

    /// Bind `dense_output` with its structural `where`-clause dim facts:
    /// when `inject` is absent, `feed_forward.seismic` requires `SN == 1`
    /// and elides `IN` (`IN == 0`). Publishing those facts lets region
    /// composition prove `ParForFusePlan::InlineUnitExtra` and absorb the
    /// residual add into the down-projection kernel.
    pub(crate) fn bound_dense_output(
        &self,
        spec: &entries::dense_output::Spec,
        port_wires: Vec<(String, RegionPortWire)>,
    ) -> RegionEntrySourceSpec {
        let mut entry = self.bound_entry::<entries::dense_output::Entry>(spec, port_wires);
        if !spec.has_inject {
            entry.bindings.known_dims.insert("SN".into(), 1);
            entry.bindings.known_dims.insert("IN".into(), 0);
        }
        entry
    }

    pub(crate) fn entry<E: KernelEntry>(
        &self,
        spec: &E::Spec,
        port_wires: Vec<(String, RegionPortWire)>,
        barrier_flags: OpBarrierFlags,
    ) -> RegionEntrySourceSpec
    where
        E::Spec: 'static,
    {
        if let Some(diagnostics) = &self.diagnostics {
            diagnostics.borrow_mut().record::<E>(spec.clone());
        }
        let derived = derive_entry_barrier_flags(
            E::SOURCE_MODULE,
            E::ENTRY_NAME,
            &port_wires,
        );
        let merged = OpBarrierFlags {
            has_sync_or_event_barrier: barrier_flags.has_sync_or_event_barrier
                || derived.has_sync_or_event_barrier,
            has_external_host_read: barrier_flags.has_external_host_read
                || derived.has_external_host_read,
            has_collective: barrier_flags.has_collective || derived.has_collective,
            has_ring_protocol: barrier_flags.has_ring_protocol || derived.has_ring_protocol,
            has_cross_step_publish: barrier_flags.has_cross_step_publish
                || derived.has_cross_step_publish,
        };
        RegionEntrySourceSpec {
            source: E::SOURCE_MODULE,
            entry_name: E::ENTRY_NAME.to_owned(),
            bindings: E::encode_spec(spec),
            precision: E::spec_precision(spec).clone(),
            port_wires,
            barrier_flags: merged,
            shared_input_key: None,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        }
    }
}

/// Mechanically derive [`OpBarrierFlags`] from a Seismic entry's declared IR
/// signature/body (`source`, `entry_name`) and bound `port_wires`.
///
/// Inspects only lexical IR tokens (ignoring comments and string literals):
/// - **Ring protocol (`has_ring_protocol` + `has_sync_or_event_barrier`)**:
///   `Ring<...>` / `Ticket<...>` / `Lease<...>` parameters or `.signal(` /
///   `.await(` / `.peek(` / `.stream(` / `.retire(` / `.drain(` invocations.
/// - **Device sync / barrier (`has_sync_or_event_barrier`)**: ring protocol or
///   explicit `barrier(` / `fence(` invocations.
/// - **Collective (`has_collective`)**: `all_reduce(` / `all_gather(` /
///   `reduce_scatter(` / `broadcast(` invocations.
/// - **External host read (`has_external_host_read`)**: non-unit entry return
///   type (`-> T`), `@ Host` / `HostVisible` / `HostNotice` signature annotations,
///   or any port wire carrying `has_external_state_effect`.
/// - **Cross-step publish (`has_cross_step_publish`)**: `publish(...)` paired
///   with a ring protocol OR a terminal `publish(...)` with no subsequent loop
///   phase in the entry body (distinguishing cross-step publication from
///   intra-entry `BatchLocal` phase fences such as `gated_delta` / `ngram_inject`).
pub(crate) fn derive_entry_barrier_flags(
    source: &str,
    entry_name: &str,
    port_wires: &[(String, RegionPortWire)],
) -> OpBarrierFlags {
    let mut flags = derive_source_ir_barrier_flags(source, entry_name);
    for (_, wire) in port_wires {
        let has_ext_state = match wire {
            RegionPortWire::Intermediate {
                has_external_state_effect,
                ..
            }
            | RegionPortWire::External {
                has_external_state_effect,
                ..
            } => *has_external_state_effect,
        };
        if has_ext_state {
            flags.has_external_host_read = true;
        }
    }
    flags
}

fn derive_source_ir_barrier_flags(source: &str, entry_name: &str) -> OpBarrierFlags {
    static CACHE: LazyLock<Mutex<HashMap<(usize, usize, String), OpBarrierFlags>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let key = (source.as_ptr() as usize, source.len(), entry_name.to_owned());
    if let Ok(guard) = CACHE.lock() {
        if let Some(&cached) = guard.get(&key) {
            return cached;
        }
    }
    let computed = scan_entry_ir_barriers(source, entry_name);
    if let Ok(mut guard) = CACHE.lock() {
        guard.insert(key, computed);
    }
    computed
}

/// Strip `//` line comments, `/* ... */` block comments, and string literals
/// into space-padded code so keyword/punctuation scanning operates strictly on
/// declared IR tokens.
fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            out.push(b' ');
            out.push(b' ');
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                out.push(b' ');
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            out.push(b' ');
            out.push(b' ');
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                out.push(if bytes[i] == b'\n' { b'\n' } else { b' ' });
                i += 1;
            }
            if i + 1 < bytes.len() {
                out.push(b' ');
                out.push(b' ');
                i += 2;
            }
        } else if bytes[i] == b'"' {
            out.push(b' ');
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    out.push(b' ');
                    out.push(b' ');
                    i += 2;
                } else {
                    out.push(b' ');
                    i += 1;
                }
            }
            if i < bytes.len() {
                out.push(b' ');
                i += 1;
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).expect("ASCII comment stripping preserves UTF-8")
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_ident_followed_by(haystack: &str, ident: &str, follow: u8) -> bool {
    let bytes = haystack.as_bytes();
    let needle = ident.as_bytes();
    if needle.is_empty() || bytes.len() < needle.len() + 1 {
        return false;
    }
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let before_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            if before_ok {
                let mut j = i + needle.len();
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == follow {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn contains_dot_call(haystack: &str, method: &str) -> bool {
    let bytes = haystack.as_bytes();
    let needle = method.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'.' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j + needle.len() <= bytes.len() && &bytes[j..j + needle.len()] == needle {
                let mut k = j + needle.len();
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < bytes.len() && bytes[k] == b'(' {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn contains_keyword_word(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let needle = word.as_bytes();
    if needle.is_empty() || bytes.len() < needle.len() {
        return false;
    }
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let before_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            let after_ok = i + needle.len() == bytes.len() || !is_ident_char(bytes[i + needle.len()]);
            if before_ok && after_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn find_balanced(bytes: &[u8], open_idx: usize, open: u8, close: u8) -> Option<usize> {
    let mut depth = 0usize;
    let mut i = open_idx;
    while i < bytes.len() {
        if bytes[i] == open {
            depth += 1;
        } else if bytes[i] == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn scan_entry_ir_barriers(source: &str, entry_name: &str) -> OpBarrierFlags {
    let cleaned = strip_comments_and_strings(source);
    let bytes = cleaned.as_bytes();
    let name_bytes = entry_name.as_bytes();

    // Locate `fn <entry_name>` header + body.
    let mut fn_sig: Option<&str> = None;
    let mut fn_body: Option<&str> = None;
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        if &bytes[i..i + 2] == b"fn"
            && (i == 0 || !is_ident_char(bytes[i - 1]))
            && bytes[i + 2].is_ascii_whitespace()
        {
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j + name_bytes.len() <= bytes.len()
                && &bytes[j..j + name_bytes.len()] == name_bytes
                && (j + name_bytes.len() == bytes.len()
                    || !is_ident_char(bytes[j + name_bytes.len()]))
            {
                let mut k = j + name_bytes.len();
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < bytes.len() && bytes[k] == b'<' {
                    if let Some(end_gen) = find_balanced(bytes, k, b'<', b'>') {
                        k = end_gen + 1;
                        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                            k += 1;
                        }
                    }
                }
                if k < bytes.len() && bytes[k] == b'(' {
                    if let Some(end_params) = find_balanced(bytes, k, b'(', b')') {
                        let sig_start = k;
                        let mut body_open = end_params + 1;
                        while body_open < bytes.len() && bytes[body_open] != b'{' {
                            body_open += 1;
                        }
                        if body_open < bytes.len() {
                            if let Some(body_close) = find_balanced(bytes, body_open, b'{', b'}') {
                                fn_sig = Some(&cleaned[sig_start..body_open]);
                                fn_body = Some(&cleaned[body_open + 1..body_close]);
                                break;
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }

    let (Some(sig), Some(body)) = (fn_sig, fn_body) else {
        return OpBarrierFlags::default();
    };

    let has_ring_protocol = contains_ident_followed_by(sig, "Ring", b'<')
        || contains_ident_followed_by(sig, "Ticket", b'<')
        || contains_ident_followed_by(sig, "Lease", b'<')
        || contains_dot_call(body, "signal")
        || contains_dot_call(body, "await")
        || contains_dot_call(body, "peek")
        || contains_dot_call(body, "stream")
        || contains_dot_call(body, "retire")
        || contains_dot_call(body, "drain");

    let has_collective = contains_ident_followed_by(body, "all_reduce", b'(')
        || contains_ident_followed_by(body, "all_gather", b'(')
        || contains_ident_followed_by(body, "reduce_scatter", b'(')
        || contains_ident_followed_by(body, "broadcast", b'(');

    let has_explicit_sync = contains_ident_followed_by(body, "barrier", b'(')
        || contains_ident_followed_by(body, "fence", b'(');

    // Non-unit return type `-> T` (after parameter list, before `where`) or `@ Host` annotation.
    let has_host_return = sig.find("->").is_some_and(|arrow| {
        let rest = &sig[arrow + 2..];
        let ret_slice = rest.split("where").next().unwrap_or(rest).trim();
        !ret_slice.is_empty() && ret_slice != "()"
    });
    let has_host_annot = contains_keyword_word(sig, "Host")
        || contains_keyword_word(sig, "HostVisible")
        || contains_keyword_word(sig, "HostNotice");
    let has_external_host_read = has_host_return || has_host_annot;

    // Distinguish cross-step `publish(...)` (paired with ring signaling OR
    // terminal publication with no subsequent loop phase in the entry) from
    // intra-entry `BatchLocal` phase fences (`gated_delta`, `ngram_inject`).
    let mut last_publish_end: Option<usize> = None;
    let body_bytes = body.as_bytes();
    let mut p = 0usize;
    while p + 7 <= body_bytes.len() {
        if &body_bytes[p..p + 7] == b"publish"
            && (p == 0 || !is_ident_char(body_bytes[p - 1]))
        {
            let mut q = p + 7;
            while q < body_bytes.len() && body_bytes[q].is_ascii_whitespace() {
                q += 1;
            }
            if q < body_bytes.len() && body_bytes[q] == b'(' {
                if let Some(end_pub) = find_balanced(body_bytes, q, b'(', b')') {
                    last_publish_end = Some(end_pub + 1);
                    p = end_pub + 1;
                    continue;
                }
            }
        }
        p += 1;
    }
    let has_cross_step_publish = if let Some(pub_end) = last_publish_end {
        let tail = &body[pub_end..];
        let has_following_compute_phase = contains_keyword_word(tail, "par")
            || contains_keyword_word(tail, "for")
            || contains_keyword_word(tail, "while")
            || contains_keyword_word(tail, "scan");
        has_ring_protocol || !has_following_compute_phase
    } else {
        false
    };

    OpBarrierFlags {
        has_sync_or_event_barrier: has_ring_protocol || has_explicit_sync,
        has_external_host_read,
        has_collective,
        has_ring_protocol,
        has_cross_step_publish,
    }
}

/// Only the storage facts needed to specialize the target step. Assessment
/// reads them from the import plan before allocating tensors. Serving reads
/// the same facts from the tensors bound to the step.
#[derive(Clone, Copy)]
pub(crate) enum RegionWeights<'a> {
    Planned(&'a crate::ModelLoadPlan),
    Bound(&'a TargetWeights, &'a [Option<NGramBuffers>], Option<&'a crate::resident_weights::ResidentPerLayer>),
}

struct RegionWeight {
    element: Element,
    scaled: bool,
    bounded: bool,
}

impl RegionWeight {
    fn gated_delta_project(
        &self,
        gate: &Self,
        mut spec: entries::gated_delta_project::Spec,
    ) -> entries::gated_delta_project::Spec {
        spec.has_qkv_bound = self.bounded;
        spec.has_gate_bound = gate.bounded;
        spec
    }

    fn dense_expand(
        &self,
        up: &Self,
        mut spec: entries::dense_expand::Spec,
    ) -> entries::dense_expand::Spec {
        spec.has_gate_scale = self.scaled;
        spec.has_up_scale = up.scaled;
        spec.has_gate_bound = self.bounded;
        spec.has_up_bound = up.bounded;
        spec
    }

    fn dense_output(
        &self,
        activation: Element,
        has_inject: bool,
        precision: PrecisionContract,
    ) -> entries::dense_output::Spec {
        entries::dense_output::Spec {
            a: activation,
            dw: self.element,
            has_inject,
            has_down_scale: self.scaled,
            has_down_bound: self.bounded,
            precision,
        }
    }

    fn project_rows(
        &self,
        input: Element,
        output: Element,
        precision: PrecisionContract,
    ) -> entries::project_rows::Spec {
        let mut spec = compiled_ops::project_rows_spec(
            input, self.element, output, self.scaled, precision,
        );
        spec.has_weight_bound = self.bounded;
        spec
    }

    fn mixer_output(
        &self,
        activation: Element,
        unrounded: bool,
        precision: PrecisionContract,
    ) -> entries::attention_output::Spec {
        let mut spec = compiled_ops::attention_output_spec(
            activation, self.element, unrounded, self.scaled, precision,
        );
        spec.has_output_bound = self.bounded;
        spec
    }
}

impl RegionWeights<'_> {
    fn ple_projection(&self) -> Result<RegionWeight, StepGraphError> {
        match self {
            Self::Planned(_) => self.role(WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::PerLayerModelProjection,
            }),
            Self::Bound(_, _, Some(ple)) => Ok(RegionWeight {
                element: ple.projection.element(),
                scaled: ple.projection.scale().is_some(),
                bounded: ple.projection.bound().is_some(),
            }),
            Self::Bound(_, _, None) => Err(StepGraphError::DispatchFailed(
                "target missing resident per-layer projection".into(),
            )),
        }
    }

    fn role(&self, role: WeightRole) -> Result<RegionWeight, StepGraphError> {
        match self {
            Self::Planned(load) => load.weight_by_role(role).map(|w| RegionWeight {
                element: w.resident,
                scaled: w.scale.is_some(),
                bounded: w.bound > 0,
            }),
            Self::Bound(weights, ..) => weights.role(role).map(|w| RegionWeight {
                element: w.values.element(),
                scaled: w.scale.is_some(),
                bounded: w.bound.is_some(),
            }),
        }
        .ok_or_else(|| StepGraphError::DispatchFailed(format!("target missing weight {role:?}")))
    }

    fn mixer(&self, block: usize, kind: WeightKind) -> Result<RegionWeight, StepGraphError> {
        self.sublayer(block, 0, kind)
    }

    fn sublayer(&self, block: usize, sublayer: u32, kind: WeightKind) -> Result<RegionWeight, StepGraphError> {
        self.role(WeightRole {
            scope: WeightScope::TargetSublayer(SublayerIndex { block: block as u32, sublayer }),
            kind,
        })
    }

    fn has_directory(&self, block: usize, scope: WeightScope) -> bool {
        match self {
            Self::Bound(_, tables, _) => tables
                .get(block)
                .and_then(Option::as_ref)
                .is_some_and(|b| b.stored.is_some()),
            Self::Planned(load) => load
                .weight_by_role(WeightRole { scope, kind: WeightKind::NGramTable })
                .and_then(|weight| weight.streamed())
                .is_some_and(|rows| matches!(rows.fill, crate::planning::TableFill::Stored)),
        }
    }
}

fn set_node(
    slots: &mut [Option<RegionEntrySourceSpec>],
    node: StepNodeId,
    spec: RegionEntrySourceSpec,
) -> Result<(), StepGraphError> {
    let idx = node.0 as usize;
    if idx >= slots.len() {
        return Err(StepGraphError::DispatchFailed(format!(
            "region spec node {node:?} out of bounds (total={})",
            slots.len()
        )));
    }
    slots[idx] = Some(spec);
    Ok(())
}

/// Build [`RegionEntrySourceSpec`]s in exact `StepNodeId(0..N)` order for every
/// operator in `layout`, wiring eligible adjacent chains (`stream_mix_down ->
/// stream_mix_up`, `dense_expand/up -> dense_output`, `short_conv_project ->
/// short_conv_rows`, `gated_delta_project -> gated_delta`, `ngram_gate ->
/// ngram_inject/add`, `embedding_rows -> repeat_rows`) with logical
/// [`RegionPortWire::Intermediate`] edges so `partition_step_dag` fuses them
/// and elides their intermediate scratch backings.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_target_region_specs(
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: RegionWeights<'_>,
    layout: &StepGraphLayout,
    precision: &PrecisionContract,
    has_mask: bool,
    total_nodes: usize,
    diagnostics: Option<&mut crate::native::DiagnosticSpecs>,
) -> Result<TargetRegionSpecs, StepGraphError> {
    let region = RegionEntries { diagnostics: diagnostics.map(std::cell::RefCell::new) };
    let mut slots: Vec<Option<RegionEntrySourceSpec>> =
        (0..total_nodes).map(|_| None).collect();
    workload::block_attention::entries(&region,&mut slots,decoder,plan,weights,layout,precision)?;
    let mut wire_to_scratch_slot: HashMap<RegionValueId, ScratchSlotId> = HashMap::new();
    let mut elidable_wire_tags: HashMap<RegionValueId, ElidableWireTag> = HashMap::new();
    // A singleton reads its backing directly and contributes no region wire.
    // Account for those users alongside all of the wires sharing a backing.
    let mut required_backings = HashSet::new();
    let mut next_vid = 1u32;
    fn alloc_vid(next_vid: &mut u32) -> RegionValueId {
        let id = RegionValueId(*next_vid);
        *next_vid += 1;
        id
    }

    let rows = layout.row_class.rows() as u64;
    let act_bytes = decoder.activation_dtype.bytes() as u64;
    let hidden = decoder.hidden;

    let set_dispatch = |slots: &mut [Option<RegionEntrySourceSpec>],
                        block: &crate::TargetBlockProgramSlot,
                        dispatch: compiled_ops::RouteDispatch,
                        grouped: bool| -> Result<(), StepGraphError> {
        use compiled_ops::RouteDispatch;
        match dispatch {
            RouteDispatch::Direct => {}
            RouteDispatch::Owned(node) => {
                let spec = if grouped {
                    region.bound_entry::<entries::routed_own_routes::Entry>(
                        &entries::routed_own_routes::Spec {
                            rebase: true,
                            precision: precision.clone(),
                        },
                        Vec::new(),
                    )
                } else {
                    region.bound_entry::<entries::routed_own_sources::Entry>(
                        &entries::routed_own_sources::Spec { precision: precision.clone() },
                        Vec::new(),
                    )
                };
                set_node(slots, node, spec)?;
            }
            RouteDispatch::Streamed { land, after } => {
                let record = block.bank().expect("streamed routed block").1.record;
                let spec = entries::routed_land::Spec {
                    sg: record.gate.unwrap_or(record.up).source,
                    su: record.up.source,
                    sd: record.down.source,
                    ug: record.gate.unwrap_or(record.up).resident,
                    uu: record.up.resident,
                    ud: record.down.resident,
                    has_file_ticket: true,
                    has_gate_dst: record.gate.is_some(),
                    precision: precision.clone(),
                };
                set_node(
                    slots,
                    land,
                    region.bound_entry::<entries::routed_land::Entry>(
                        &spec, Vec::new(),
                    ),
                )?;
                if let compiled_ops::AfterLanding::Site(node) = after {
                    let form = crate::experts::SiteForm::of(block.bank().expect("CPU site bank").0);
                    let request = entries::routed_site_request::Spec {
                        a: form.activation,
                        precision: precision.clone(),
                    };
                    set_node(
                        slots,
                        node,
                        region.bound_entry::<entries::routed_site_request::Entry>(
                            &request, Vec::new(),
                        ),
                    )?;
                }
                if let compiled_ops::AfterLanding::Group(node) = after {
                    set_node(
                        slots,
                        node,
                        region.bound_entry::<entries::routed_group_sources::Entry>(
                            &entries::routed_group_sources::Spec { precision: precision.clone() },
                            Vec::new(),
                        ),
                    )?;
                }
            }
        }
        Ok(())
    };

    let set_down = |slots: &mut [Option<RegionEntrySourceSpec>],
                    binding: &crate::operators::routed::GeneralRoutedBinding,
                    stage: &compiled_ops::GeneralRoutedStageNodes,
                    has_tier: bool| -> Result<(), StepGraphError> {
        let combine = if let Some(project) = stage.project {
            let down = compiled_ops::routed_down_project_spec(
                binding, entries::routed_down_project::DecodePass::Full, has_tier, precision.clone(),
            );
            set_node(
                slots,
                project,
                region.bound_entry::<entries::routed_down_project::Entry>(
                    &down, Vec::new(),
                ),
            )?;
            if let Some(norm) = binding.expert_output_norm {
                debug_assert!(!binding.shape.supports_cpu_site());
                let spec = compiled_ops::routed_down_norm_combine_spec(
                    binding, Element::f32(), norm, precision.clone(),
                );
                region.bound_entry::<entries::routed_down_norm_combine::Entry>(
                    &spec, Vec::new(),
                )
            } else {
                let spec = compiled_ops::routed_down_sited_spec(
                    binding, Element::f32(), true, precision.clone(),
                );
                region.bound_entry::<entries::routed_down_sited::Entry>(
                    &spec, Vec::new(),
                )
            }
        } else {
            let residual = if binding.latent.is_some() { binding.activation } else { Element::f32() };
            let spec = compiled_ops::routed_down_spec(
                binding, residual, has_tier, precision.clone(),
            );
            region.bound_entry::<entries::routed_down::Entry>(
                &spec, Vec::new(),
            )
        };
        set_node(slots, stage.combine, combine)
    };

    // Track an immediately preceding post-norm residual producer (`out: &mut [O, D] f32`
    // or `&mut [M, D] f32` writing `next_hidden`) so the immediately adjacent next-sublayer
    // consumer (`cons_node.0 == prod_node.0 + 1`, reading `active_hidden` as rank-2 `[M, D] f32`)
    // can fuse cleanly with it via a shared materialized external `"shared_hidden"` port and
    // matching `shared_input_key`, without eliding the residual write to global memory.
    let mut pending_post_norm: Option<(StepNodeId, bool, String)> = None;
    let try_wire_from_pending_post_norm =
        |slots: &mut [Option<RegionEntrySourceSpec>],
         pending: &mut Option<(StepNodeId, bool, String)>,
         cons_node: StepNodeId,
         cons_hidden_port: &str,
         cons_has_out_rows: bool| {
            let Some((prod_node, prod_has_out_rows, key)) = pending.take() else {
                return;
            };
            if cons_node.0 != prod_node.0 + 1 {
                return;
            }
            let prod_idx = prod_node.0 as usize;
            let cons_idx = cons_node.0 as usize;
            let Some(_) = slots.get(prod_idx).and_then(|s| s.as_ref()) else {
                return;
            };
            let Some(cons_op) = slots.get(cons_idx).and_then(|s| s.as_ref()) else {
                return;
            };
            if cons_op.shared_input_key.is_some() {
                return;
            }
            let shared_hidden_mut = RegionPortWire::External {
                name: "shared_hidden".to_owned(),
                is_mut: true,
                escaped_external: true,
                has_external_state_effect: false,
            };
            let shared_hidden_ro = RegionPortWire::External {
                name: "shared_hidden".to_owned(),
                is_mut: false,
                escaped_external: false,
                has_external_state_effect: false,
            };
            let share_out_rows = prod_has_out_rows && cons_has_out_rows;
            let shared_out_rows = RegionPortWire::External {
                name: "shared_out_rows".to_owned(),
                is_mut: false,
                escaped_external: false,
                has_external_state_effect: false,
            };
            if let Some(prod_op) = slots[prod_idx].as_mut() {
                prod_op.shared_input_key = Some(key.clone());
                prod_op.port_wires.push(("out".to_owned(), shared_hidden_mut));
                if share_out_rows {
                    prod_op
                        .port_wires
                        .push(("out_rows".to_owned(), shared_out_rows.clone()));
                }
            }
            if let Some(cons_op) = slots[cons_idx].as_mut() {
                cons_op.shared_input_key = Some(key);
                cons_op
                    .port_wires
                    .push((cons_hidden_port.to_owned(), shared_hidden_ro));
                if share_out_rows {
                    cons_op
                        .port_wires
                        .push(("out_rows".to_owned(), shared_out_rows));
                }
            }
        };

    // 1. Entry stage
    {
        let emb_spec = compiled_ops::target_embedding_spec(plan, precision.clone());
        if let Some(repeat_node) = layout.entry_repeat.filter(|_| layout.entry.tail() == layout.entry.embedding) {
            let widened_vid = alloc_vid(&mut next_vid);
            let emb_wires = vec![(
                "widened".to_owned(),
                RegionPortWire::Intermediate {
                    value_id: widened_vid,
                    is_producer: true,
                    byte_size: rows.saturating_mul(hidden).saturating_mul(4),
                    escaped_external: false,
                    has_implicit_or_inverse_consumer: false,
                    has_external_state_effect: false,
                },
            )];
            let rep_wires = vec![(
                "rows".to_owned(),
                RegionPortWire::Intermediate {
                    value_id: widened_vid,
                    is_producer: false,
                    byte_size: rows.saturating_mul(hidden).saturating_mul(4),
                    escaped_external: false,
                    has_implicit_or_inverse_consumer: false,
                    has_external_state_effect: false,
                },
            )];
            set_node(
                &mut slots,
                layout.entry.embedding,
                region.bound_entry::<entries::embedding_rows::Entry>(
                    &emb_spec,
                    emb_wires,
                ),
            )?;
            let rep_spec = compiled_ops::repeat_rows_spec(precision.clone());
            set_node(
                &mut slots,
                repeat_node,
                region.bound_entry::<entries::repeat_rows::Entry>(
                    &rep_spec,
                    rep_wires,
                ),
            )?;
        } else {
            set_node(
                &mut slots,
                layout.entry.embedding,
                region.bound_entry::<entries::embedding_rows::Entry>(
                    &emb_spec,
                    Vec::new(),
                ),
            )?;
            if let Some(repeat_node) = layout.entry_repeat {
                let spec = compiled_ops::repeat_rows_spec(precision.clone());
                set_node(
                    &mut slots,
                    repeat_node,
                    region.bound_entry::<entries::repeat_rows::Entry>(
                        &spec,
                        Vec::new(),
                    ),
                )?;
            }
        }

        if let Some(norm_node) = layout.entry.norm {
            let Some(crate::EntryNormBinding::Weighted(norm_elem)) = plan.entry_norm() else {
                unreachable!("the checked entry plan supplies weighted RMS for this node")
            };
            let spec = compiled_ops::entry_norm_spec(norm_elem, precision.clone());
            set_node(
                &mut slots,
                norm_node,
                region.bound_entry::<entries::readout_features_rows::Entry>(
                    &spec,
                    Vec::new(),
                ),
            )?;
            if layout.entry.tail() == norm_node && layout.entry_repeat.is_none() {
                pending_post_norm = Some((norm_node, true, "entry_post_norm_hidden".to_owned()));
            }
        }
        for &node in &layout.entry.conditioning {
            let spec = compiled_ops::conditioning_overlay_spec(precision.clone());
            set_node(
                &mut slots,
                node,
                region.bound_entry::<entries::conditioning_overlay::Entry>(
                    &spec,
                    Vec::new(),
                ),
            )?;
        }

        if let (Some(proj_node), Some(inputs_node), Some(ple)) = (
            layout.entry_per_layer_proj,
            layout.entry_per_layer_inputs,
            plan.per_layer(),
        ) {
            let proj_spec = weights.ple_projection()?
                .project_rows(ple.activation, Element::f32(), precision.clone());
            set_node(
                &mut slots,
                proj_node,
                region.bound_entry::<entries::project_rows::Entry>(
                    &proj_spec,
                    Vec::new(),
                ),
            )?;
            let inputs_spec = entries::per_layer_inputs::Spec {
                tw: ple.table,
                nw: ple.norm,
                precision: precision.clone(),
            };
            set_node(
                &mut slots,
                inputs_node,
                region.bound_entry::<entries::per_layer_inputs::Entry>(
                    &inputs_spec,
                    Vec::new(),
                ),
            )?;
        }
    }

    // Helper for LowRankGated stream_mix_down -> stream_mix_up fusion (optionally
    // preceded by an intra-region `stream_join` writing `shared_hidden`).
    #[allow(clippy::too_many_arguments)]
    fn record_stream_mix(
        region: &RegionEntries<'_>,
        slots: &mut [Option<RegionEntrySourceSpec>],
        next_vid: &mut u32,
        elidable_wire_tags: &mut HashMap<RegionValueId, ElidableWireTag>,
        mix_nodes: compiled_ops::StreamMixStageNodes,
        site: crate::operators::streams::SiteEntryBindings,
        rows: u64,
        act_bytes: u64,
        streams: u64,
        rank: u64,
        precision: &PrecisionContract,
        join_shared_key: Option<String>,
    ) -> Result<(), StepGraphError> {
        let up_node = mix_nodes.up.ok_or_else(|| {
            StepGraphError::DispatchFailed("LowRankGated stream mix missing up node".into())
        })?;
        let low_vid = RegionValueId(*next_vid);
        *next_vid += 1;
        let inv_vid = RegionValueId(*next_vid);
        *next_vid += 1;
        elidable_wire_tags.insert(low_vid, ElidableWireTag::StreamMixLow);
        elidable_wire_tags.insert(inv_vid, ElidableWireTag::StreamMixInverse);

        let low_bytes = rows.saturating_mul(rank).saturating_mul(act_bytes);
        let inv_bytes = rows.saturating_mul(streams).saturating_mul(4);

        let shared_hidden = RegionPortWire::External {
            name: "shared_hidden".to_owned(),
            is_mut: false,
            escaped_external: false,
            has_external_state_effect: false,
        };
        let shared_norm = RegionPortWire::External {
            name: "shared_norm".to_owned(),
            is_mut: false,
            escaped_external: false,
            has_external_state_effect: false,
        };

        let down_wires = vec![
            ("hidden".to_owned(), shared_hidden.clone()),
            ("norm".to_owned(), shared_norm.clone()),
            (
                "low".to_owned(),
                RegionPortWire::Intermediate {
                    value_id: low_vid,
                    is_producer: true,
                    byte_size: low_bytes,
                    escaped_external: false,
                    has_implicit_or_inverse_consumer: false,
                    has_external_state_effect: false,
                },
            ),
            (
                "inverse".to_owned(),
                RegionPortWire::Intermediate {
                    value_id: inv_vid,
                    is_producer: true,
                    byte_size: inv_bytes,
                    escaped_external: false,
                    has_implicit_or_inverse_consumer: false,
                    has_external_state_effect: false,
                },
            ),
        ];
        let up_wires = vec![
            ("hidden".to_owned(), shared_hidden),
            ("norm".to_owned(), shared_norm),
            (
                "low".to_owned(),
                RegionPortWire::Intermediate {
                    value_id: low_vid,
                    is_producer: false,
                    byte_size: low_bytes,
                    escaped_external: false,
                    has_implicit_or_inverse_consumer: false,
                    has_external_state_effect: false,
                },
            ),
            (
                "inverse".to_owned(),
                RegionPortWire::Intermediate {
                    value_id: inv_vid,
                    is_producer: false,
                    byte_size: inv_bytes,
                    escaped_external: false,
                    has_implicit_or_inverse_consumer: false,
                    has_external_state_effect: false,
                },
            ),
        ];

        let down_spec =
            compiled_ops::stream_mix_down_spec(&site.down, site.down.injected(), precision.clone());
        let up_spec = compiled_ops::stream_mix_up_spec(&site.up, precision.clone());
        let p_idx = mix_nodes.primary.0 as usize;
        let u_idx = up_node.0 as usize;
        if p_idx >= slots.len() || u_idx >= slots.len() {
            return Err(StepGraphError::DispatchFailed(
                "stream_mix region spec node out of bounds".into(),
            ));
        }
        let mut down_op = region.bound_entry::<entries::stream_mix_down::Entry>(
            &down_spec,
            down_wires,
        );
        down_op.shared_input_key = join_shared_key;
        slots[p_idx] = Some(down_op);
        slots[u_idx] = Some(region.bound_entry::<entries::stream_mix_up::Entry>(
            &up_spec,
            up_wires,
        ));
        Ok(())
    }

    let (hc_streams, hc_rank) = match &decoder.residual {
        ResidualForm::HyperConnections(hc) => {
            let r = match hc.mixing {
                HyperConnectionMixing::LowRankGated { rank } => rank,
                HyperConnectionMixing::Sinkhorn { .. } => 1,
            };
            (hc.streams, r)
        }
        _ => (1, 1),
    };

    // 2. Per-block stages (`0..N`)
    for (block_idx, (block_nodes, block_slot)) in
        layout.blocks.iter().zip(plan.blocks().iter()).enumerate()
    {
        let decoder_block = &decoder.blocks[block_idx];
        let mixer_sublayer = &decoder_block.sublayers[0];
        let low_rank_streams = match block_slot.block_streams() {
            Some(BlockStreams::LowRank(sb)) => Some(sb),
            _ => None,
        };
        let sinkhorn_streams = match block_slot.block_streams() {
            Some(BlockStreams::Sinkhorn(sk)) => Some(sk),
            _ => None,
        };
        let has_streams = low_rank_streams.is_some() || sinkhorn_streams.is_some();

        if let Some(mix_nodes) = block_nodes.mixer_stream_mix {
            if let Some(sb) = low_rank_streams {
                record_stream_mix(
                    &region,
                    &mut slots,
                    &mut next_vid,
                    &mut elidable_wire_tags,
                    mix_nodes,
                    sb.entries().mixer,
                    rows,
                    act_bytes,
                    hc_streams,
                    hc_rank,
                    precision,
                    None,
                )?;
            } else if let Some(sk) = sinkhorn_streams {
                let sk_spec = compiled_ops::stream_mix_sinkhorn_spec(&sk, precision.clone());
                set_node(
                    &mut slots,
                    mix_nodes.primary,
                    region.bound_entry::<entries::stream_mix_sinkhorn::Entry>(
                        &sk_spec,
                        Vec::new(),
                    ),
                )?;
            }
        }

        // 2a. Mixer stage
        match (&block_nodes.mixer, block_slot.mixer()) {
            (MixerStageNodes::BlockAttention(_), MixerProgramSlot::Attention(_)) => {
                pending_post_norm = None;
            }
            (MixerStageNodes::ShortConv(sc_nodes), MixerProgramSlot::ShortConv(binding)) => {
                let b_w = weights.mixer(block_idx, WeightKind::ShortConvInputGate)?;
                let c_w = weights.mixer(block_idx, WeightKind::ShortConvOutputGate)?;
                let x_w = weights.mixer(block_idx, WeightKind::ShortConvValue)?;
                let out_w = weights.mixer(block_idx, WeightKind::RecurrentOutput)?;

                let proj_vid = alloc_vid(&mut next_vid);
                if let Some(qkv_slot) = layout.scratch.qkv {
                    wire_to_scratch_slot.insert(proj_vid, qkv_slot);
                }
                elidable_wire_tags.insert(
                    proj_vid,
                    ElidableWireTag::ShortConvProj {
                        channels: binding.shape.channels,
                    },
                );
                let proj_bytes = rows
                    .saturating_mul(2 * binding.shape.channels)
                    .saturating_mul(4);

                let proj_spec = compiled_ops::short_conv_project_spec(
                    &binding,
                    b_w.scaled,
                    c_w.scaled,
                    x_w.scaled,
                    precision.clone(),
                );
                let conv_spec = compiled_ops::short_conv_rows_spec(&binding, precision.clone());

                set_node(
                    &mut slots,
                    sc_nodes.project,
                    region.bound_entry::<entries::short_conv_project::Entry>(
                        &proj_spec,
                        vec![(
                            "out".to_owned(),
                            RegionPortWire::Intermediate {
                                value_id: proj_vid,
                                is_producer: true,
                                byte_size: proj_bytes,
                                escaped_external: false,
                                has_implicit_or_inverse_consumer: false,
                                has_external_state_effect: false,
                            },
                        )],
                    ),
                )?;
                try_wire_from_pending_post_norm(
                    &mut slots,
                    &mut pending_post_norm,
                    sc_nodes.project,
                    "residual",
                    false,
                );
                set_node(
                    &mut slots,
                    sc_nodes.conv,
                    region.bound_entry::<entries::short_conv_rows::Entry>(
                        &conv_spec,
                        vec![(
                            "projection".to_owned(),
                            RegionPortWire::Intermediate {
                                value_id: proj_vid,
                                is_producer: false,
                                byte_size: proj_bytes,
                                escaped_external: false,
                                has_implicit_or_inverse_consumer: false,
                                has_external_state_effect: false,
                            },
                        )],
                    ),
                )?;

                match binding.tail {
                    SublayerTail::Residual => {
                        if has_streams {
                            let spec = out_w.project_rows(binding.activation, Element::f32(), precision.clone());
                            set_node(
                                &mut slots,
                                sc_nodes.output,
                                region.bound_entry::<entries::project_rows::Entry>(
                                    &spec,
                                    Vec::new(),
                                ),
                            )?;
                        } else {
                            let spec = out_w.mixer_output(
                                binding.activation, false, precision.clone(),
                            );
                            set_node(
                                &mut slots,
                                sc_nodes.output,
                                region.bound_entry::<entries::attention_output::Entry>(
                                    &spec,
                                    Vec::new(),
                                ),
                            )?;
                        }
                    }
                    SublayerTail::PostNorm { norm, .. } => {
                        let proj_spec = out_w.project_rows(binding.activation, Element::f32(), precision.clone());
                        set_node(
                            &mut slots,
                            sc_nodes.output,
                            region.bound_entry::<entries::project_rows::Entry>(
                                &proj_spec,
                                Vec::new(),
                            ),
                        )?;
                        if let Some(tail_node) = block_nodes.mixer_tail {
                            let tail_spec = compiled_ops::post_norm_residual_spec(norm, precision.clone());
                            set_node(
                                &mut slots,
                                tail_node,
                                region.bound_entry::<entries::post_norm_residual::Entry>(
                                    &tail_spec,
                                    Vec::new(),
                                ),
                            )?;
                            pending_post_norm = Some((
                                tail_node,
                                true,
                                format!("block_{block_idx}_mixer_post_norm_hidden"),
                            ));
                        }
                    }
                    SublayerTail::GatedPostNorm { norm, gate } => {
                        let proj_spec = out_w.project_rows(binding.activation, Element::f32(), precision.clone());
                        set_node(
                            &mut slots,
                            sc_nodes.output,
                            region.bound_entry::<entries::project_rows::Entry>(
                                &proj_spec,
                                Vec::new(),
                            ),
                        )?;
                        if let Some(tail_node) = block_nodes.mixer_tail {
                            let tail_spec = compiled_ops::gated_post_norm_residual_spec(
                                norm,
                                gate,
                                precision.clone(),
                            );
                            set_node(
                                &mut slots,
                                tail_node,
                                region.bound_entry::<entries::gated_post_norm_residual::Entry>(
                                    &tail_spec,
                                    Vec::new(),
                                ),
                            )?;
                            pending_post_norm = Some((
                                tail_node,
                                true,
                                format!("block_{block_idx}_mixer_post_norm_hidden"),
                            ));
                        }
                    }
                }
            }
            (MixerStageNodes::Attention(attn_nodes), MixerProgramSlot::Attention(binding)) => {
                let has_input_norm = has_sublayer_norm(&mixer_sublayer.input);
                let Operator::Attention(attention) = &mixer_sublayer.op else {
                    unreachable!("attention binding requires an attention contract")
                };
                let mut proj_spec = compiled_ops::attention_project_spec(
                    &binding,
                    entries::attention_project::ProjectMode::Full,
                    has_input_norm,
                    precision.clone(),
                );
                let metadata = |kind| weights.mixer(block_idx, kind).map(|w| (w.scaled, w.bounded));
                (proj_spec.has_query_scale, proj_spec.has_query_bound) =
                    metadata(crate::operators::attention::query_segment_kind(attention))?;
                if proj_spec.has_key_weight {
                    (proj_spec.has_key_scale, proj_spec.has_key_bound) = metadata(WeightKind::Key)?;
                }
                if proj_spec.has_value_weight {
                    (proj_spec.has_value_scale, proj_spec.has_value_bound) = metadata(WeightKind::Value)?;
                }
                if proj_spec.has_gate_weight {
                    (proj_spec.has_gate_scale, proj_spec.has_gate_bound) = metadata(WeightKind::AttentionGate)?;
                }
                set_node(
                    &mut slots,
                    attn_nodes.project,
                    region.bound_entry::<entries::attention_project::Entry>(
                        &proj_spec,
                        Vec::new(),
                    ),
                )?;
                try_wire_from_pending_post_norm(
                    &mut slots,
                    &mut pending_post_norm,
                    attn_nodes.project,
                    "hidden",
                    false,
                );

                if let Some(rank) = attn_nodes.rank {
                    let widen = entries::widen_rows::Spec {
                        a: binding.activation,
                        precision: precision.clone(),
                    };
                    set_node(&mut slots, rank.wide, region.bound_entry::<entries::widen_rows::Entry>(
                        &widen, Vec::new(),
                    ))?;
                    let mut up = compiled_ops::attention_low_rank_query_up_spec(&binding, precision.clone())
                        .expect("query up requires a rank");
                    (up.has_query_scale, up.has_query_bound) =
                        metadata(crate::operators::attention::query_kind(attention))?;
                    set_node(&mut slots, rank.up, region.bound_entry::<entries::attention_project::Entry>(
                        &up, Vec::new(),
                    ))?;
                }
                if let Some(node) = attn_nodes.absorb {
                    let spec = weights.mixer(block_idx, WeightKind::QueryKeys)?
                        .project_rows(binding.activation, binding.activation, precision.clone());
                    set_node(&mut slots, node, region.bound_entry::<entries::project_rows::Entry>(
                        &spec, Vec::new(),
                    ))?;
                }
                if let (Some(sel_nodes), Some(sel_binding)) =
                    (attn_nodes.selection, binding.selection)
                {
                    for (node, spec) in [
                        (
                            sel_nodes.project,
                            compiled_ops::attention_selection_project_spec(
                                &binding,
                                has_input_norm,
                                precision.clone(),
                            ),
                        ),
                        (
                            sel_nodes.auxiliary,
                            compiled_ops::attention_selection_auxiliary_spec(
                                &binding,
                                has_input_norm,
                                precision.clone(),
                            ),
                        ),
                    ] {
                        let Some(node) = node else { continue };
                        let spec = spec.expect("an indexer projection node has a declared segment");
                        set_node(
                            &mut slots,
                            node,
                            region.bound_entry::<entries::attention_project::Entry>(
                                &spec,
                                Vec::new(),
                            ),
                        )?;
                    }
                    let pool_spec = compiled_ops::pool_rows_spec_from_selection(
                        &binding,
                        &sel_binding,
                        precision.clone(),
                    );
                    let mut pool = region.bound_entry::<entries::pool_rows::Entry>(
                        &pool_spec,
                        Vec::new(),
                    );
                    let dim = |value| {
                        u32::try_from(value).map_err(|_| {
                            StepGraphError::DispatchFailed(format!(
                                "block {block_idx} indexer dimension {value} exceeds u32"
                            ))
                        })
                    };
                    let pairs = dim(binding.shape.widths.rotary_pairs)?;
                    let width = dim(sel_binding.indexer.width)?;
                    pool.bindings.known_dims.extend([
                        ("P".into(), pairs),
                        ("W".into(), width),
                        ("C".into(), 1 + sel_binding.keys.gt() as u32),
                    ]);
                    set_node(&mut slots, sel_nodes.pool, pool)?;
                    let score_spec = compiled_ops::indexer_score_spec_from_selection(
                        &binding,
                        &sel_binding,
                        precision.clone(),
                    );
                    let mut score = region.bound_entry::<entries::indexer_score::Entry>(
                        &score_spec,
                        Vec::new(),
                    );
                    // The indexer can be narrower than the attention heads.
                    // Its query and key views have extent 2 * P + S.
                    score.bindings.known_dims.extend([
                        ("P".into(), pairs),
                        ("S".into(), width - 2 * pairs),
                        ("H".into(), dim(sel_binding.indexer.heads)?),
                        ("N".into(), dim(sel_binding.shape.units())?),
                    ]);
                    set_node(&mut slots, sel_nodes.score, score)?;
                    let topk_spec =
                        compiled_ops::rows_topk_spec_from_selection(&sel_binding, precision.clone());
                    set_node(
                        &mut slots,
                        sel_nodes.topk,
                        region.bound_entry::<entries::rows_topk::Entry>(
                            &topk_spec,
                            Vec::new(),
                        ),
                    )?;
                    let reads_spec = compiled_ops::unit_reads_spec(true, precision.clone());
                    set_node(
                        &mut slots,
                        sel_nodes.reads,
                        region.bound_entry::<entries::unit_reads::Entry>(
                            &reads_spec,
                            Vec::new(),
                        ),
                    )?;
                }

                if let Some(stage) = attn_nodes.picked {
                    let act_elem = match decoder.activation_dtype {
                        ActivationDType::F16 => Element::f16(),
                        ActivationDType::BF16 => Element::bf16(),
                    };
                    workload::attention::picked::register(
                        &region,
                        stage,
                        &binding,
                        plan,
                        block_idx,
                        decoder.context_limit,
                        layout.row_class,
                        act_elem,
                        has_input_norm,
                        precision,
                        metadata,
                        |node, entry| set_node(&mut slots, node, entry),
                    )?;
                }

                // Proven rotary pair count `P`, non-rotary tail `S = W - 2*P`, head width
                // `W = 2*P + S`, KV head count `KV`, and query heads per KV group `G`.
                // `attention_kv` and `attention_append` parameterize head dim as `2 * P + S`,
                // so inserting `P` and `S` folds `2 * P + S` to a static constant during
                // monomorphization and scheduling (unlocking register-resident `DecodeSplitKv`
                // and optimal `Fa2Prefill` tiles).
                let attn_rotary_pairs = decoder_block
                    .sublayers
                    .first()
                    .and_then(|s| match &s.op {
                        Operator::Attention(a) => {
                            crate::operators::attention::rotary_components(&a.rotary)
                                .ok()
                                .map(|v| v.len() as u64)
                        }
                        _ => None,
                    });
                let attn_ps = attn_rotary_pairs.and_then(|p| {
                    let w = binding.shape.widths.width;
                    let two_p = p.checked_mul(2)?;
                    if two_p <= w {
                        Some((u32::try_from(p).ok()?, u32::try_from(w - two_p).ok()?))
                    } else {
                        None
                    }
                });

                if let Some(app_node) = attn_nodes.append {
                    let app_spec =
                        compiled_ops::attention_append_spec_from_binding(&binding, precision.clone());
                    let mut app_entry = region.bound_entry::<entries::attention_append::Entry>(
                        &app_spec,
                        Vec::new(),
                    );
                    if let Some((p, s)) = attn_ps {
                        app_entry.bindings.known_dims.insert("P".into(), p);
                        app_entry.bindings.known_dims.insert("S".into(), s);
                    }
                    if let Ok(kv) = u32::try_from(binding.shape.widths.kv_heads) {
                        if kv > 0 {
                            app_entry.bindings.known_dims.insert("KV".into(), kv);
                        }
                    }
                    set_node(&mut slots, app_node, app_entry)?;
                }

                let kv_spec = compiled_ops::attention_kv_spec_from_binding(&binding, precision.clone());
                let mut kv_entry = region.bound_entry::<entries::attention_kv::Entry>(
                    &kv_spec,
                    Vec::new(),
                );
                // Proven head width `W = 2*P + S` (never `q.last` when interleaved gates are
                // present), rotary pairs `P`, non-rotary tail `S`, KV heads `KV`, and query
                // heads per KV group `G` for register-budgeted decode & FA2 prefill plans.
                if let Some((p, s)) = attn_ps {
                    kv_entry.bindings.known_dims.insert("P".into(), p);
                    kv_entry.bindings.known_dims.insert("S".into(), s);
                }
                if let Ok(kv) = u32::try_from(binding.shape.widths.kv_heads) {
                    if kv > 0 {
                        kv_entry.bindings.known_dims.insert("KV".into(), kv);
                    }
                }
                if let Ok(g) = u32::try_from(binding.shape.widths.group) {
                    if g > 0 {
                        kv_entry.bindings.known_dims.insert("G".into(), g);
                    }
                }
                if binding.picked.is_some() {
                    let picks = u32::try_from(binding.shape.widths.picks)
                        .map_err(|_| StepGraphError::DispatchFailed(format!("block {block_idx}: picked count exceeds u32")))?;
                    kv_entry.bindings.known_dims.insert("KS".into(), picks);
                }
                set_node(&mut slots, attn_nodes.kv, kv_entry)?;

                if let Some(node) = attn_nodes.grouped_output {
                    let a = weights.mixer(block_idx, WeightKind::AttentionOutputGrouped)?;
                    let spec = a.project_rows(binding.activation, binding.activation, precision.clone());
                    set_node(
                        &mut slots,
                        node,
                        region.bound_entry::<entries::project_rows::Entry>(&spec, Vec::new()),
                    )?;
                }
                let out_w = weights.mixer(block_idx, WeightKind::AttentionOutput)?;
                match binding.tail {
                    SublayerTail::Residual => {
                        if has_streams {
                            let spec = out_w.project_rows(binding.activation, Element::f32(), precision.clone());
                            set_node(
                                &mut slots,
                                attn_nodes.output,
                                region.bound_entry::<entries::project_rows::Entry>(
                                    &spec,
                                    Vec::new(),
                                ),
                            )?;
                        } else {
                            let spec = out_w.mixer_output(
                                binding.activation, plan.shard().is_some_and(|s| s.attention_sharded), precision.clone(),
                            );
                            set_node(
                                &mut slots,
                                attn_nodes.output,
                                region.bound_entry::<entries::attention_output::Entry>(
                                    &spec,
                                    Vec::new(),
                                ),
                            )?;
                        }
                    }
                    SublayerTail::PostNorm { norm, .. } => {
                        let proj_spec = out_w.project_rows(binding.activation, Element::f32(), precision.clone());
                        set_node(
                            &mut slots,
                            attn_nodes.output,
                            region.bound_entry::<entries::project_rows::Entry>(
                                &proj_spec,
                                Vec::new(),
                            ),
                        )?;
                        if let Some(tail_node) = block_nodes.mixer_tail {
                            let tail_spec = compiled_ops::post_norm_residual_spec(norm, precision.clone());
                            set_node(
                                &mut slots,
                                tail_node,
                                region.bound_entry::<entries::post_norm_residual::Entry>(
                                    &tail_spec,
                                    Vec::new(),
                                ),
                            )?;
                            pending_post_norm = Some((
                                tail_node,
                                true,
                                format!("block_{block_idx}_mixer_post_norm_hidden"),
                            ));
                        }
                    }
                    SublayerTail::GatedPostNorm { norm, gate } => {
                        let proj_spec = out_w.project_rows(binding.activation, Element::f32(), precision.clone());
                        set_node(
                            &mut slots,
                            attn_nodes.output,
                            region.bound_entry::<entries::project_rows::Entry>(
                                &proj_spec,
                                Vec::new(),
                            ),
                        )?;
                        if let Some(tail_node) = block_nodes.mixer_tail {
                            let tail_spec = compiled_ops::gated_post_norm_residual_spec(
                                norm,
                                gate,
                                precision.clone(),
                            );
                            set_node(
                                &mut slots,
                                tail_node,
                                region.bound_entry::<entries::gated_post_norm_residual::Entry>(
                                    &tail_spec,
                                    Vec::new(),
                                ),
                            )?;
                            pending_post_norm = Some((
                                tail_node,
                                true,
                                format!("block_{block_idx}_mixer_post_norm_hidden"),
                            ));
                        }
                    }
                }
            }
            (MixerStageNodes::Recurrent(rec_nodes), MixerProgramSlot::Recurrent(binding)) => {
                let has_input_norm = has_sublayer_norm(&mixer_sublayer.input);
                let out_w = weights.mixer(block_idx, WeightKind::RecurrentOutput)?;

                // The recurrence state belongs to the model. Its width is
                // fixed even when token counts and history are late-bound.
                let width = u32::try_from(binding.width).map_err(|_| {
                    StepGraphError::DispatchFailed(format!("block {block_idx}: recurrent width exceeds u32"))
                })?;
                let with_state_width = |mut entry: RegionEntrySourceSpec| {
                    entry.bindings.known_dims.insert("W".into(), width);
                    entry
                };
                if let Some(expand) = rec_nodes.expand {
                    let qkv = weights.mixer(block_idx, WeightKind::RecurrentQueryKeyValue)?;
                    let gate = weights.mixer(block_idx, WeightKind::RecurrentGate)?;
                    let alpha = weights.mixer(block_idx, WeightKind::RecurrentAlpha)?;
                    let beta = weights.mixer(block_idx, WeightKind::RecurrentBeta)?;
                    let project = entries::attention_project::Spec {
                        mode: entries::attention_project::ProjectMode::Full,
                        a: binding.activation,
                        nw: binding.norm,
                        y: binding.activation,
                        iy: binding.activation,
                        qw: qkv.element,
                        gw: gate.element,
                        kw: alpha.element,
                        vw: beta.element,
                        iqw: binding.activation,
                        ikw: binding.activation,
                        has_input_norm,
                        has_query_weight: true,
                        has_gate_weight: true,
                        has_key_weight: true,
                        has_value_weight: true,
                        has_indexer_query_weight: false,
                        has_indexer_key_weight: false,
                        has_query_scale: qkv.scaled,
                        has_gate_scale: gate.scaled,
                        has_key_scale: alpha.scaled,
                        has_value_scale: beta.scaled,
                        has_query_bound: qkv.bounded,
                        has_gate_bound: gate.bounded,
                        has_key_bound: alpha.bounded,
                        has_value_bound: beta.bounded,
                        has_query_out: true,
                        has_gate_out: true,
                        has_key_out: true,
                        has_value_out: true,
                        has_indexer_query_out: false,
                        has_indexer_key_out: false,
                        precision: precision.clone(),
                    };
                    set_node(&mut slots, rec_nodes.project, region.bound_entry::<entries::attention_project::Entry>(
                        &project, Vec::new(),
                    ))?;
                    for (node, kind) in [
                        (expand.gate, WeightKind::RecurrentGateUp),
                        (expand.decay, WeightKind::RecurrentAlphaUp),
                    ] {
                        let up = weights.mixer(block_idx, kind)?
                            .project_rows(binding.activation, binding.activation, precision.clone());
                        set_node(&mut slots, node, region.bound_entry::<entries::project_rows::Entry>(
                            &up, Vec::new(),
                        ))?;
                    }
                    let step = compiled_ops::kimi_delta_spec_from_binding(&binding, precision.clone());
                    set_node(&mut slots, rec_nodes.step, with_state_width(region.bound_entry::<entries::kimi_delta::Entry>(
                        &step, Vec::new(),
                    )))?;
                } else {
                    let proj_vid = alloc_vid(&mut next_vid);
                    if let Some(qkv_slot) = layout.scratch.qkv {
                        wire_to_scratch_slot.insert(proj_vid, qkv_slot);
                    }
                    elidable_wire_tags.insert(
                        proj_vid,
                        ElidableWireTag::GatedDeltaProj {
                            nk: binding.key_heads,
                            nv: binding.value_heads,
                            width: binding.width,
                        },
                    );
                    let proj_cols = DeltaShape::from(binding).projected_cols();
                    let proj_bytes = rows.saturating_mul(proj_cols).saturating_mul(act_bytes);

                    let qkv = weights.mixer(block_idx, WeightKind::RecurrentQueryKeyValue)?;
                    let gate = weights.mixer(block_idx, WeightKind::RecurrentGate)?;
                    let proj_spec = qkv.gated_delta_project(
                        &gate,
                        compiled_ops::gated_delta_project_spec(&binding, has_input_norm, precision.clone()),
                    );
                    let step_spec = compiled_ops::gated_delta_spec_from_binding(&binding, precision.clone());

                    set_node(
                        &mut slots,
                        rec_nodes.project,
                        with_state_width(region.bound_entry::<entries::gated_delta_project::Entry>(
                            &proj_spec,
                            vec![(
                                "out".to_owned(),
                                RegionPortWire::Intermediate {
                                    value_id: proj_vid,
                                    is_producer: true,
                                    byte_size: proj_bytes,
                                    escaped_external: false,
                                    has_implicit_or_inverse_consumer: false,
                                    has_external_state_effect: false,
                                },
                            )],
                        )),
                    )?;
                    set_node(
                        &mut slots,
                        rec_nodes.step,
                        with_state_width(region.bound_entry::<entries::gated_delta::Entry>(
                            &step_spec,
                            vec![(
                                "projection".to_owned(),
                                RegionPortWire::Intermediate {
                                    value_id: proj_vid,
                                    is_producer: false,
                                    byte_size: proj_bytes,
                                    escaped_external: false,
                                    has_implicit_or_inverse_consumer: false,
                                    has_external_state_effect: false,
                                },
                            )],
                        )),
                    )?;
                }

                if has_streams {
                    let spec = out_w.project_rows(binding.activation, Element::f32(), precision.clone());
                    set_node(
                        &mut slots,
                        rec_nodes.output,
                        region.bound_entry::<entries::project_rows::Entry>(
                            &spec,
                            Vec::new(),
                        ),
                    )?;
                } else {
                    let spec = out_w.mixer_output(
                        binding.activation, plan.shard().is_some_and(|s| s.recurrent_sharded), precision.clone(),
                    );
                    set_node(
                        &mut slots,
                        rec_nodes.output,
                        region.bound_entry::<entries::attention_output::Entry>(
                            &spec,
                            Vec::new(),
                        ),
                    )?;
                }

                if let Some(tail_node) = block_nodes.mixer_tail {
                    match &mixer_sublayer.output {
                        OutputForm::PostNorm(_) => {
                            let spec = compiled_ops::post_norm_residual_spec(
                                binding.norm,
                                precision.clone(),
                            );
                            set_node(
                                &mut slots,
                                tail_node,
                                region.bound_entry::<entries::post_norm_residual::Entry>(
                                    &spec,
                                    Vec::new(),
                                ),
                            )?;
                            pending_post_norm = Some((
                                tail_node,
                                true,
                                format!("block_{block_idx}_mixer_post_norm_hidden"),
                            ));
                        }
                        OutputForm::GatedPostNorm { .. } => {
                            let spec = compiled_ops::gated_post_norm_residual_spec(
                                binding.norm,
                                binding.norm,
                                precision.clone(),
                            );
                            set_node(
                                &mut slots,
                                tail_node,
                                region.bound_entry::<entries::gated_post_norm_residual::Entry>(
                                    &spec,
                                    Vec::new(),
                                ),
                            )?;
                            pending_post_norm = Some((
                                tail_node,
                                true,
                                format!("block_{block_idx}_mixer_post_norm_hidden"),
                            ));
                        }
                        _ => {}
                    }
                }
            }
            (
                MixerStageNodes::StateSpace(ss_nodes),
                MixerProgramSlot::StateSpace(binding),
            ) => {
                let has_input_norm = matches!(&mixer_sublayer.input, InputNorm::Rms(_));
                let proj_w =
                    weights.mixer(block_idx, WeightKind::StateSpaceProjection)?;
                let out_w = weights.mixer(block_idx, WeightKind::RecurrentOutput)?;

                let mut proj_spec = state_space_project_spec(
                    &binding,
                    has_input_norm,
                    proj_w.scaled,
                    precision.clone(),
                );
                proj_spec.has_query_bound = proj_w.bounded;
                let step_spec = state_space_step_spec(&binding, precision.clone());
                let gate_spec = state_space_gate_spec(&binding, precision.clone());

                set_node(
                    &mut slots,
                    ss_nodes.project,
                    region.bound_entry::<entries::attention_project::Entry>(
                        &proj_spec,
                        Vec::new(),
                    ),
                )?;
                try_wire_from_pending_post_norm(
                    &mut slots,
                    &mut pending_post_norm,
                    ss_nodes.project,
                    "hidden",
                    false,
                );
                set_node(
                    &mut slots,
                    ss_nodes.step,
                    region.bound_entry::<entries::state_space::Entry>(
                        &step_spec,
                        Vec::new(),
                    ),
                )?;
                set_node(
                    &mut slots,
                    ss_nodes.gate,
                    region.bound_entry::<entries::state_space_gate::Entry>(
                        &gate_spec,
                        Vec::new(),
                    ),
                )?;

                if has_streams {
                    let spec = out_w.project_rows(binding.activation, Element::f32(), precision.clone());
                    set_node(
                        &mut slots,
                        ss_nodes.output,
                        region.bound_entry::<entries::project_rows::Entry>(
                            &spec,
                            Vec::new(),
                        ),
                    )?;
                } else {
                    let spec = out_w.mixer_output(
                        binding.activation, false, precision.clone(),
                    );
                    set_node(
                        &mut slots,
                        ss_nodes.output,
                        region.bound_entry::<entries::attention_output::Entry>(
                            &spec,
                            Vec::new(),
                        ),
                    )?;
                }

                if let Some(tail_node) = block_nodes.mixer_tail {
                    match &mixer_sublayer.output {
                        OutputForm::PostNorm(_) | OutputForm::ScaledPostNorm { .. } => {
                            let post_norm =
                                weights.mixer(block_idx, WeightKind::PostNorm)?;
                            let spec = compiled_ops::post_norm_residual_spec(
                                post_norm.element,
                                precision.clone(),
                            );
                            set_node(
                                &mut slots,
                                tail_node,
                                region.bound_entry::<entries::post_norm_residual::Entry>(
                                    &spec,
                                    Vec::new(),
                                ),
                            )?;
                            pending_post_norm = Some((
                                tail_node,
                                true,
                                format!("block_{block_idx}_mixer_post_norm_hidden"),
                            ));
                        }
                        OutputForm::GatedPostNorm { .. } => {
                            let post_norm =
                                weights.mixer(block_idx, WeightKind::PostNorm)?;
                            let res_gate =
                                weights.mixer(block_idx, WeightKind::ResidualScale)?;
                            let spec = compiled_ops::gated_post_norm_residual_spec(
                                post_norm.element,
                                res_gate.element,
                                precision.clone(),
                            );
                            set_node(
                                &mut slots,
                                tail_node,
                                region.bound_entry::<entries::gated_post_norm_residual::Entry>(
                                    &spec,
                                    Vec::new(),
                                ),
                            )?;
                            pending_post_norm = Some((
                                tail_node,
                                true,
                                format!("block_{block_idx}_mixer_post_norm_hidden"),
                            ));
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                return Err(StepGraphError::DispatchFailed(format!(
                    "mismatched mixer stage at block {block_idx}"
                )));
            }
        }

        let wire_join_into_ffn_mix = block_nodes.mixer_stream_join.is_some()
            && block_nodes.ffn_stream_mix.is_some()
            && low_rank_streams.is_some();
        let join_mix_key = wire_join_into_ffn_mix
            .then(|| format!("block_{block_idx}_ffn_stream_hidden"));

        if let Some(join_node) = block_nodes.mixer_stream_join {
            let is_sk = sinkhorn_streams.is_some();
            let join_spec = compiled_ops::stream_join_spec(
                if is_sk {
                    entries::stream_join::StreamJoinMode::Sinkhorn
                } else {
                    entries::stream_join::StreamJoinMode::Diagonal
                },
                true,
                is_sk,
                precision.clone(),
            );
            let join_wires = if wire_join_into_ffn_mix {
                vec![(
                    "result".to_owned(),
                    RegionPortWire::External {
                        name: "shared_hidden".to_owned(),
                        is_mut: true,
                        escaped_external: true,
                        has_external_state_effect: false,
                    },
                )]
            } else {
                Vec::new()
            };
            let mut join_op = region.bound_entry::<entries::stream_join::Entry>(
                &join_spec,
                join_wires,
            );
            join_op.shared_input_key = join_mix_key.clone();
            set_node(&mut slots, join_node, join_op)?;
        }

        if let Some(mix_nodes) = block_nodes.ffn_stream_mix {
            if let Some(sb) = low_rank_streams {
                let ffn_site = sb.entries().feed_forward.ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "block {block_idx} ffn_stream_mix missing feed_forward site"
                    ))
                })?;
                record_stream_mix(
                    &region,
                    &mut slots,
                    &mut next_vid,
                    &mut elidable_wire_tags,
                    mix_nodes,
                    ffn_site,
                    rows,
                    act_bytes,
                    hc_streams,
                    hc_rank,
                    precision,
                    join_mix_key,
                )?;
            } else if let Some(sk) = sinkhorn_streams {
                let sk_spec = compiled_ops::stream_mix_sinkhorn_spec(&sk, precision.clone());
                set_node(
                    &mut slots,
                    mix_nodes.primary,
                    region.bound_entry::<entries::stream_mix_sinkhorn::Entry>(
                        &sk_spec,
                        Vec::new(),
                    ),
                )?;
            }
        }

        let probe = block_nodes.router_probe;
        for node in [probe.replace_input, probe.capture].into_iter().flatten() {
            set_node(
                &mut slots,
                node,
                region.bound_entry::<entries::feature_copy::Entry>(
                    &entries::feature_copy::Spec { a: Element::f32(), precision: precision.clone() },
                    Vec::new(),
                ),
            )?;
        }

        // 2b. Optional feed-forward stage
        match (&block_nodes.ffn, block_slot.feed_forward()) {
            (None, None) => {}
            (Some(FfnStageNodes::Dense(ffn_nodes)), Some(FeedForwardProgramSlot::Dense(binding))) => {
                let ffn_sublayer = decoder_block.sublayers.get(1).ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!("block {block_idx} missing FFN sublayer"))
                })?;
                let has_input_norm = has_sublayer_norm(&ffn_sublayer.input);

                let fuse_dense = matches!(binding.tail, SublayerTail::Residual);
                let (exp_wires, out_wires) = if fuse_dense {
                    let prod_vid = alloc_vid(&mut next_vid);
                    if let Some(ffn_slot) = layout.scratch.ffn_inter {
                        wire_to_scratch_slot.insert(prod_vid, ffn_slot);
                    }
                    elidable_wire_tags.insert(
                        prod_vid,
                        ElidableWireTag::DenseInter {
                            features: binding.features,
                        },
                    );
                    let prod_bytes = rows
                        .saturating_mul(binding.features)
                        .saturating_mul(act_bytes);
                    let shared_out_rows = RegionPortWire::External {
                        name: "shared_out_rows".to_owned(),
                        is_mut: false,
                        escaped_external: false,
                        has_external_state_effect: false,
                    };
                    (
                        vec![
                            ("out_rows".to_owned(), shared_out_rows.clone()),
                            (
                                "out".to_owned(),
                                RegionPortWire::Intermediate {
                                    value_id: prod_vid,
                                    is_producer: true,
                                    byte_size: prod_bytes,
                                    escaped_external: false,
                                    has_implicit_or_inverse_consumer: false,
                                    has_external_state_effect: false,
                                },
                            ),
                        ],
                        vec![
                            ("out_rows".to_owned(), shared_out_rows),
                            (
                                "product".to_owned(),
                                RegionPortWire::Intermediate {
                                    value_id: prod_vid,
                                    is_producer: false,
                                    byte_size: prod_bytes,
                                    escaped_external: false,
                                    has_implicit_or_inverse_consumer: false,
                                    has_external_state_effect: false,
                                },
                            ),
                        ],
                    )
                } else {
                    required_backings.insert(ElidableWireTag::DenseInter { features: binding.features });
                    (Vec::new(), Vec::new())
                };

                if binding.gate.is_some() {
                    let gate = weights.sublayer(block_idx, 1, WeightKind::DenseGate)?;
                    let up = weights.sublayer(block_idx, 1, WeightKind::DenseUp)?;
                    let exp_spec = gate.dense_expand(&up,
                        compiled_ops::dense_expand_spec(&binding, has_input_norm, precision.clone()),
                    );
                    set_node(
                        &mut slots,
                        ffn_nodes.expand,
                        region.bound_entry::<entries::dense_expand::Entry>(
                            &exp_spec,
                            exp_wires,
                        ),
                    )?;
                } else {
                    let up_spec = compiled_ops::dense_up_spec(&binding, has_input_norm, precision.clone());
                    set_node(
                        &mut slots,
                        ffn_nodes.expand,
                        region.bound_entry::<entries::dense_up::Entry>(
                            &up_spec,
                            exp_wires,
                        ),
                    )?;
                }
                if !fuse_dense {
                    try_wire_from_pending_post_norm(
                        &mut slots,
                        &mut pending_post_norm,
                        ffn_nodes.expand,
                        "residual",
                        true,
                    );
                } else {
                    pending_post_norm = None;
                }

                let down = weights.sublayer(block_idx, 1, WeightKind::DenseDown)?;
                match binding.tail {
                    SublayerTail::Residual => {
                        let out_spec = down.dense_output(
                            binding.activation,
                            has_streams && block_nodes.ffn_stream_join.is_none(),
                            precision.clone(),
                        );
                        set_node(
                            &mut slots,
                            ffn_nodes.output,
                            region.bound_dense_output(&out_spec, out_wires),
                        )?;
                    }
                    SublayerTail::PostNorm { norm, .. } => {
                        let proj_spec = down.project_rows(binding.activation, Element::f32(), precision.clone());
                        set_node(
                            &mut slots,
                            ffn_nodes.output,
                            region.bound_entry::<entries::project_rows::Entry>(
                                &proj_spec,
                                Vec::new(),
                            ),
                        )?;
                        if let Some(tail_node) = block_nodes.ffn_tail {
                            let tail_spec = compiled_ops::post_norm_residual_spec(norm, precision.clone());
                            set_node(
                                &mut slots,
                                tail_node,
                                region.bound_entry::<entries::post_norm_residual::Entry>(
                                    &tail_spec,
                                    Vec::new(),
                                ),
                            )?;
                            pending_post_norm = Some((
                                tail_node,
                                true,
                                format!("block_{block_idx}_ffn_post_norm_hidden"),
                            ));
                        }
                    }
                    SublayerTail::GatedPostNorm { norm, gate } => {
                        let proj_spec = down.project_rows(binding.activation, Element::f32(), precision.clone());
                        set_node(
                            &mut slots,
                            ffn_nodes.output,
                            region.bound_entry::<entries::project_rows::Entry>(
                                &proj_spec,
                                Vec::new(),
                            ),
                        )?;
                        if let Some(tail_node) = block_nodes.ffn_tail {
                            let tail_spec = compiled_ops::gated_post_norm_residual_spec(
                                norm,
                                gate,
                                precision.clone(),
                            );
                            set_node(
                                &mut slots,
                                tail_node,
                                region.bound_entry::<entries::gated_post_norm_residual::Entry>(
                                    &tail_spec,
                                    Vec::new(),
                                ),
                            )?;
                            pending_post_norm = Some((
                                tail_node,
                                true,
                                format!("block_{block_idx}_ffn_post_norm_hidden"),
                            ));
                        }
                    }
                }
            }
            (
                Some(FfnStageNodes::Routed(r_nodes)),
                Some(FeedForwardProgramSlot::Routed(binding)),
            ) => {
                let ffn_sublayer = decoder_block.sublayers.get(1).ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!("block {block_idx} missing FFN sublayer"))
                })?;
                let inject_streams = has_streams && block_nodes.ffn_stream_join.is_none();
                let has_input_norm = has_sublayer_norm(&ffn_sublayer.input);
                let bank_binding = block_slot.bank().map(|(_, b)| b);
                let banked = bank_binding.is_some_and(|b| !b.resident);
                let has_tier = bank_binding.is_some_and(|b| !b.resident && b.tier > 0);
                set_dispatch(&mut slots, block_slot, r_nodes.dispatch, r_nodes.group.is_some())?;
                let owned_decode = matches!(r_nodes.dispatch, compiled_ops::RouteDispatch::Owned(_))
                    && r_nodes.group.is_none();
                if banked {
                    let mut route_spec = compiled_ops::routed_route_streamed_spec(
                        &binding,
                        has_input_norm,
                        precision.clone(),
                    );
                    let record = bank_binding.expect("streamed routed block").record;
                    route_spec.has_forced_routes = probe.force_routes;
                    route_spec.sg = record.gate.unwrap_or(record.up).source;
                    route_spec.su = record.up.source;
                    route_spec.sd = record.down.source;
                    set_node(
                        &mut slots,
                        r_nodes.route,
                        region.bound_entry::<entries::routed_route_streamed::Entry>(
                            &route_spec,
                            Vec::new(),
                        ),
                    )?;
                } else {
                    let spec = if owned_decode {
                        region.bound_entry::<entries::routed_route_shared::Entry>(
                            &compiled_ops::routed_route_shared_spec(
                                &binding, has_input_norm, precision.clone(),
                            ),
                            Vec::new(),
                        )
                    } else {
                        region.bound_entry::<entries::routed_route::Entry>(
                            &compiled_ops::routed_route_spec(
                                &binding, has_input_norm, precision.clone(),
                            ),
                            Vec::new(),
                        )
                    };
                    set_node(&mut slots, r_nodes.route, spec)?;
                    try_wire_from_pending_post_norm(
                        &mut slots,
                        &mut pending_post_norm,
                        r_nodes.route,
                        "residual",
                        false,
                    );
                }
                if let Some(group_node) = r_nodes.group {
                    let group_spec = compiled_ops::routed_group_spec(precision.clone());
                    set_node(
                        &mut slots,
                        group_node,
                        region.bound_entry::<entries::routed_group::Entry>(
                            &group_spec,
                            Vec::new(),
                        ),
                    )?;
                    let exp_spec = compiled_ops::routed_experts_spec_from_routed(
                        &binding,
                        banked,
                        precision.clone(),
                    );
                    set_node(
                        &mut slots,
                        r_nodes.experts,
                        region.bound_entry::<entries::routed_experts::Entry>(
                            &exp_spec,
                            Vec::new(),
                        ),
                    )?;
                    let comb_spec =
                        compiled_ops::routed_combine_spec(&binding, inject_streams, precision.clone());
                    set_node(
                        &mut slots,
                        r_nodes.output,
                        region.bound_entry::<entries::routed_combine::Entry>(
                            &comb_spec,
                            Vec::new(),
                        ),
                    )?;
                } else if banked || owned_decode {
                    if let Some(sh_exp_node) = r_nodes.shared_expand {
                        let gate = weights.sublayer(block_idx, 1, WeightKind::SharedGate)?;
                        let up = weights.sublayer(block_idx, 1, WeightKind::SharedUp)?;
                        let sh_spec = entries::dense_expand::Spec {
                            act: entries::dense_expand::GluActivation::Silu,
                            glu_limit: None,
                            gate_cap: None,
                            up_cap: None,
                            a: binding.activation,
                            nw: binding.norm,
                            gw: binding.shared_gate,
                            uw: binding.shared_up,
                            has_norm: has_input_norm,
                            has_gate_scale: gate.scaled,
                            has_up_scale: up.scaled,
                            has_gate_bound: gate.bounded,
                            has_up_bound: up.bounded,
                            precision: precision.clone(),
                        };
                        set_node(
                            &mut slots,
                            sh_exp_node,
                            region.bound_entry::<entries::dense_expand::Entry>(
                                &sh_spec,
                                Vec::new(),
                            ),
                        )?;
                    }
                    let gu_spec = entries::routed_gate_up::Spec {
                        act: entries::routed_gate_up::GluActivation::Silu,
                        glu_limit: None,
                        gate_cap: None,
                        up_cap: None,
                        a: binding.activation,
                        egw: binding.expert_gate,
                        euw: binding.expert_up,
                        has_tier_gate: has_tier,
                        has_tier_up: has_tier,
                        has_gate_scale: binding.scales.gate > 0,
                        has_up_scale: binding.scales.up > 0,
                        precision: precision.clone(),
                    };
                    set_node(
                        &mut slots,
                        r_nodes.experts,
                        region.bound_entry::<entries::routed_gate_up::Entry>(
                            &gu_spec,
                            Vec::new(),
                        ),
                    )?;
                } else {
                    let exp_spec = compiled_ops::routed_expand_spec(&binding, precision.clone());
                    set_node(
                        &mut slots,
                        r_nodes.experts,
                        region.bound_entry::<entries::routed_expand::Entry>(
                            &exp_spec,
                            Vec::new(),
                        ),
                    )?;
                }
                if r_nodes.group.is_none() && banked {
                    let out_spec = compiled_ops::routed_output_streamed_spec(
                        &binding,
                        inject_streams,
                        has_tier,
                        r_nodes.dispatch.site().is_some(),
                        precision.clone(),
                    );
                    set_node(
                        &mut slots,
                        r_nodes.output,
                        region.bound_entry::<entries::routed_output_streamed::Entry>(
                            &out_spec,
                            Vec::new(),
                        ),
                    )?;
                } else if r_nodes.group.is_none() {
                    let out_spec = compiled_ops::routed_output_spec(
                        binding.activation,
                        binding.expert_down,
                        binding.shared_down,
                        inject_streams,
                        false,
                        precision.clone(),
                    );
                    set_node(
                        &mut slots,
                        r_nodes.output,
                        region.bound_entry::<entries::routed_output::Entry>(
                            &out_spec,
                            Vec::new(),
                        ),
                    )?;
                }
            }
            (
                Some(FfnStageNodes::GeneralRouted(gr_nodes)),
                Some(FeedForwardProgramSlot::GeneralRouted(binding)),
            ) => {
                let banked = block_slot.bank().is_some_and(|(_, b)| !b.resident);
                let has_tier = block_slot.bank().is_some_and(|(_, b)| !b.resident && b.tier > 0);
                if let (
                    Some(sh_exp),
                    Some(sh_out),
                    Some((sg_el, su_el, sd_el)),
                    Some((sf, sh_expansion)),
                ) = (
                    gr_nodes.shared_expand,
                    gr_nodes.shared_output,
                    binding.shared,
                    binding.shape.shared,
                ) {
                    let dense_b = DenseBinding {
                        features: sf,
                        norm: binding.norm,
                        gate: sg_el,
                        up: su_el,
                        down: sd_el,
                        activation: binding.activation,
                        function: sh_expansion.activation,
                        limit: sh_expansion.limit,
                        tail: SublayerTail::Residual,
                        scales: binding.scales.shared,
                    };
                    if dense_b.gate.is_some() {
                        let gate = weights.sublayer(block_idx, 1, WeightKind::SharedGate)?;
                        let up = weights.sublayer(block_idx, 1, WeightKind::SharedUp)?;
                        let exp_spec = gate.dense_expand(&up,
                            compiled_ops::dense_expand_spec(&dense_b, !binding.plain_input, precision.clone()),
                        );
                        set_node(
                            &mut slots,
                            sh_exp,
                            region.bound_entry::<entries::dense_expand::Entry>(
                                &exp_spec,
                                Vec::new(),
                            ),
                        )?;
                    } else {
                        let up_spec = compiled_ops::dense_up_spec(&dense_b, !binding.plain_input, precision.clone());
                        set_node(
                            &mut slots,
                            sh_exp,
                            region.bound_entry::<entries::dense_up::Entry>(
                                &up_spec,
                                Vec::new(),
                            ),
                        )?;
                    }
                    if let Some(node) = gr_nodes.shared_norm {
                        let projection = weights.sublayer(block_idx, 1, WeightKind::SharedDown)?
                            .project_rows(binding.activation, Element::f32(), precision.clone());
                        set_node(&mut slots, sh_out, region.bound_entry::<entries::project_rows::Entry>(
                            &projection, Vec::new(),
                        ))?;
                        let spec = compiled_ops::post_norm_residual_spec(
                            binding.shared_output_norm.expect("shared RMS"), precision.clone(),
                        );
                        set_node(&mut slots, node, region.bound_entry::<entries::post_norm_residual::Entry>(
                            &spec, Vec::new(),
                        ))?;
                    } else {
                        let spec = weights.sublayer(block_idx, 1, WeightKind::SharedDown)?
                            .dense_output(binding.activation, false, precision.clone());
                        set_node(&mut slots, sh_out, region.bound_dense_output(&spec, Vec::new()))?;
                    }
                    try_wire_from_pending_post_norm(
                        &mut slots,
                        &mut pending_post_norm,
                        sh_exp,
                        "residual",
                        true,
                    );
                }

                set_dispatch(&mut slots, block_slot, gr_nodes.dispatch, gr_nodes.group.is_some())?;
                if banked {
                    let record = block_slot.bank().expect("streamed routed block").1.record;
                    let mut sel_spec = compiled_ops::routed_select_streamed_spec(&binding, precision.clone());
                    sel_spec.has_forced_routes = probe.force_routes;
                    sel_spec.sg = record.gate.unwrap_or(record.up).source;
                    sel_spec.su = record.up.source;
                    sel_spec.sd = record.down.source;
                    set_node(
                        &mut slots,
                        gr_nodes.select,
                        region.bound_entry::<entries::routed_select_streamed::Entry>(
                            &sel_spec,
                            Vec::new(),
                        ),
                    )?;
                } else {
                    let sel_spec = compiled_ops::routed_select_spec(&binding, precision.clone());
                    set_node(
                        &mut slots,
                        gr_nodes.select,
                        region.bound_entry::<entries::routed_select::Entry>(
                            &sel_spec,
                            Vec::new(),
                        ),
                    )?;
                    try_wire_from_pending_post_norm(
                        &mut slots,
                        &mut pending_post_norm,
                        gr_nodes.select,
                        "residual",
                        false,
                    );
                }

                if binding.latent.is_some() {
                    let projection = weights.sublayer(block_idx, 1, WeightKind::LatentDown)?
                        .project_rows(binding.activation, binding.activation, precision.clone());
                    set_node(&mut slots, gr_nodes.latent_down.expect("latent down"),
                        region.bound_entry::<entries::project_rows::Entry>(&projection, Vec::new()))?;
                    let output = weights.sublayer(block_idx, 1, WeightKind::LatentUp)?
                        .dense_output(binding.activation, false, precision.clone());
                    set_node(&mut slots, gr_nodes.latent_up.expect("latent up"),
                        region.bound_dense_output(&output, Vec::new()))?;
                }
                for node in [gr_nodes.rotate_input, gr_nodes.rotate_product].into_iter().flatten() {
                    let spec = entries::block_fwht_256::Spec { a: binding.activation, precision: precision.clone() };
                    set_node(&mut slots, node, region.bound_entry::<entries::block_fwht_256::Entry>(
                        &spec, Vec::new(),
                    ))?;
                }
                if let Some(group_node) = gr_nodes.group {
                    let group_spec = compiled_ops::routed_group_spec(precision.clone());
                    set_node(
                        &mut slots,
                        group_node,
                        region.bound_entry::<entries::routed_group::Entry>(
                            &group_spec,
                            Vec::new(),
                        ),
                    )?;
                    if binding.shape.experts_expansion.gated {
                        let exp_spec = compiled_ops::routed_experts_spec_from_general(
                            &binding,
                            banked,
                            precision.clone(),
                        );
                        set_node(
                            &mut slots,
                            gr_nodes.experts,
                            region.bound_entry::<entries::routed_experts::Entry>(
                                &exp_spec,
                                Vec::new(),
                            ),
                        )?;
                    } else {
                        let exp_spec = compiled_ops::routed_experts_up_spec_from_general(
                            &binding,
                            banked,
                            precision.clone(),
                        );
                        set_node(
                            &mut slots,
                            gr_nodes.experts,
                            region.bound_entry::<entries::routed_experts_up::Entry>(
                                &exp_spec,
                                Vec::new(),
                            ),
                        )?;
                    }
                    if let Some(node) = gr_nodes.group_norm {
                        let spec = compiled_ops::routed_expert_norm_spec(
                            &binding, binding.expert_output_norm.expect("expert RMS"), precision.clone(),
                        );
                        set_node(&mut slots, node, region.bound_entry::<entries::routed_expert_norm::Entry>(
                            &spec, Vec::new(),
                        ))?;
                    }
                    let scat_spec = compiled_ops::routed_scatter_spec(
                        &binding,
                        if binding.latent.is_some() { binding.activation } else { Element::f32() },
                        precision.clone(),
                    );
                    set_node(
                        &mut slots,
                        gr_nodes.combine,
                        region.bound_entry::<entries::routed_scatter::Entry>(
                            &scat_spec,
                            Vec::new(),
                        ),
                    )?;
                } else {
                    if binding.shape.experts_expansion.gated {
                        let gu_spec =
                            compiled_ops::routed_gate_up_spec(&binding, has_tier, precision.clone());
                        set_node(
                            &mut slots,
                            gr_nodes.experts,
                            region.bound_entry::<entries::routed_gate_up::Entry>(
                                &gu_spec,
                                Vec::new(),
                            ),
                        )?;
                    } else {
                        let up_spec = compiled_ops::routed_up_spec(&binding, has_tier, precision.clone());
                        set_node(
                            &mut slots,
                            gr_nodes.experts,
                            region.bound_entry::<entries::routed_up::Entry>(
                                &up_spec,
                                Vec::new(),
                            ),
                        )?;
                    }
                    set_down(&mut slots, &binding, &gr_nodes, has_tier)?;
                }
                if let SublayerTail::GatedPostNorm { norm, gate } = binding.tail {
                    let tail = block_nodes.ffn_tail.expect("gated routed tail");
                    let spec = compiled_ops::gated_post_norm_residual_spec(norm, gate, precision.clone());
                    set_node(&mut slots, tail, region.bound_entry::<entries::gated_post_norm_residual::Entry>(
                        &spec, Vec::new(),
                    ))?;
                    pending_post_norm = Some((tail, true, format!("block_{block_idx}_ffn_post_norm_hidden")));
                }
            }
            (
                Some(FfnStageNodes::Parallel(p_nodes)),
                Some(FeedForwardProgramSlot::Parallel(binding)),
            ) => {
                let banked = block_slot.bank().is_some_and(|(_, b)| !b.resident);
                let has_tier = block_slot.bank().is_some_and(|(_, b)| !b.resident && b.tier > 0);
                required_backings.insert(ElidableWireTag::DenseInter { features: binding.dense.features });
                let (exp_spec, down_spec) = workload::parallel::dense_specs(
                    block_idx, &binding.dense, |role| weights.role(role), precision,
                )?;
                set_node(
                    &mut slots,
                    p_nodes.dense_expand,
                    region.bound_entry::<entries::dense_expand::Entry>(
                        &exp_spec,
                        Vec::new(),
                    ),
                )?;
                try_wire_from_pending_post_norm(
                    &mut slots,
                    &mut pending_post_norm,
                    p_nodes.dense_expand,
                    "residual",
                    true,
                );
                set_node(
                    &mut slots,
                    p_nodes.dense_down,
                    region.bound_entry::<entries::project_rows::Entry>(
                        &down_spec,
                        Vec::new(),
                    ),
                )?;

                let gr_nodes = p_nodes.routed;
                let gr_binding = &binding.routed;
                set_dispatch(&mut slots, block_slot, gr_nodes.dispatch, gr_nodes.group.is_some())?;
                if banked {
                    let record = block_slot.bank().expect("streamed routed block").1.record;
                    let mut sel_spec = compiled_ops::routed_select_streamed_spec(gr_binding, precision.clone());
                    sel_spec.has_forced_routes = probe.force_routes;
                    sel_spec.sg = record.gate.unwrap_or(record.up).source;
                    sel_spec.su = record.up.source;
                    sel_spec.sd = record.down.source;
                    set_node(
                        &mut slots,
                        gr_nodes.select,
                        region.bound_entry::<entries::routed_select_streamed::Entry>(
                            &sel_spec,
                            Vec::new(),
                        ),
                    )?;
                } else {
                    let sel_spec = compiled_ops::routed_select_spec(gr_binding, precision.clone());
                    set_node(
                        &mut slots,
                        gr_nodes.select,
                        region.bound_entry::<entries::routed_select::Entry>(
                            &sel_spec,
                            Vec::new(),
                        ),
                    )?;
                }
                if let Some(group_node) = gr_nodes.group {
                    let group_spec = compiled_ops::routed_group_spec(precision.clone());
                    set_node(
                        &mut slots,
                        group_node,
                        region.bound_entry::<entries::routed_group::Entry>(
                            &group_spec,
                            Vec::new(),
                        ),
                    )?;
                    if gr_binding.shape.experts_expansion.gated {
                        let exp_spec = compiled_ops::routed_experts_spec_from_general(
                            gr_binding,
                            banked,
                            precision.clone(),
                        );
                        set_node(
                            &mut slots,
                            gr_nodes.experts,
                            region.bound_entry::<entries::routed_experts::Entry>(
                                &exp_spec,
                                Vec::new(),
                            ),
                        )?;
                    } else {
                        let exp_spec = compiled_ops::routed_experts_up_spec_from_general(
                            gr_binding,
                            banked,
                            precision.clone(),
                        );
                        set_node(
                            &mut slots,
                            gr_nodes.experts,
                            region.bound_entry::<entries::routed_experts_up::Entry>(
                                &exp_spec,
                                Vec::new(),
                            ),
                        )?;
                    }
                    let scat_spec = compiled_ops::routed_scatter_spec(
                        gr_binding,
                        Element::f32(),
                        precision.clone(),
                    );
                    set_node(
                        &mut slots,
                        gr_nodes.combine,
                        region.bound_entry::<entries::routed_scatter::Entry>(
                            &scat_spec,
                            Vec::new(),
                        ),
                    )?;
                } else {
                    if gr_binding.shape.experts_expansion.gated {
                        let gu_spec =
                            compiled_ops::routed_gate_up_spec(gr_binding, has_tier, precision.clone());
                        set_node(
                            &mut slots,
                            gr_nodes.experts,
                            region.bound_entry::<entries::routed_gate_up::Entry>(
                                &gu_spec,
                                Vec::new(),
                            ),
                        )?;
                    } else {
                        let up_spec = compiled_ops::routed_up_spec(gr_binding, has_tier, precision.clone());
                        set_node(
                            &mut slots,
                            gr_nodes.experts,
                            region.bound_entry::<entries::routed_up::Entry>(
                                &up_spec,
                                Vec::new(),
                            ),
                        )?;
                    }
                    set_down(&mut slots, gr_binding, &gr_nodes, has_tier)?;
                }
                let tail_spec = compiled_ops::moe_tail_spec(binding.norm, precision.clone());
                set_node(
                    &mut slots,
                    p_nodes.moe_tail,
                    region.bound_entry::<entries::moe_tail::Entry>(
                        &tail_spec,
                        Vec::new(),
                    ),
                )?;
                pending_post_norm = Some((
                    p_nodes.moe_tail,
                    false,
                    format!("block_{block_idx}_moe_tail_hidden"),
                ));
            }
            _ => {
                return Err(StepGraphError::DispatchFailed(format!(
                    "mismatched FFN stage at block {block_idx}"
                )));
            }
        }

        if let Some(join_node) = block_nodes.ffn_stream_join {
            let sinkhorn = sinkhorn_streams.is_some();
            let join_spec = compiled_ops::stream_join_spec(
                if sinkhorn {
                    entries::stream_join::StreamJoinMode::Sinkhorn
                } else {
                    entries::stream_join::StreamJoinMode::Diagonal
                },
                true,
                sinkhorn,
                precision.clone(),
            );
            set_node(
                &mut slots,
                join_node,
                region.bound_entry::<entries::stream_join::Entry>(
                    &join_spec,
                    Vec::new(),
                ),
            )?;
        }

        // 2b2. Optional per-layer input (PLE) stage
        if let (Some(ple_nodes), Some(ple_binding)) = (block_nodes.per_layer, block_slot.per_layer())
        {
            let sublayer = decoder_block.sublayers.iter()
                .position(|s| matches!(s.op, Operator::PerLayerInput(_)))
                .expect("per-layer node has a contract") as u32;
            let gate = weights.sublayer(block_idx, sublayer, WeightKind::PerLayerGate)?;
            let projection = weights.sublayer(block_idx, sublayer, WeightKind::PerLayerProjection)?;
            let gate_spec = entries::per_layer_gate::Spec {
                act: entries::per_layer_gate::GateActivation::GeluTanh,
                a: ple_binding.activation,
                gw: gate.element,
                has_gate_scale: gate.scaled,
                precision: precision.clone(),
            };
            set_node(
                &mut slots,
                ple_nodes.gate,
                region.bound_entry::<entries::per_layer_gate::Entry>(
                    &gate_spec,
                    Vec::new(),
                ),
            )?;
            try_wire_from_pending_post_norm(
                &mut slots,
                &mut pending_post_norm,
                ple_nodes.gate,
                "hidden",
                false,
            );
            let proj_spec = projection.project_rows(
                ple_binding.activation, Element::f32(), precision.clone(),
            );
            set_node(
                &mut slots,
                ple_nodes.project,
                region.bound_entry::<entries::project_rows::Entry>(
                    &proj_spec,
                    Vec::new(),
                ),
            )?;
            let norm_el = match ple_binding.tail {
                SublayerTail::PostNorm { norm, .. } => norm,
                _ => ple_binding.activation,
            };
            let pn_spec = compiled_ops::post_norm_residual_spec(norm_el, precision.clone());
            set_node(
                &mut slots,
                ple_nodes.post_norm,
                region.bound_entry::<entries::post_norm_residual::Entry>(
                    &pn_spec,
                    Vec::new(),
                ),
            )?;
            pending_post_norm = Some((
                ple_nodes.post_norm,
                true,
                format!("block_{block_idx}_ple_post_norm_hidden"),
            ));
        }

        // 2c. Optional NGram stage
        if let (Some(ng_nodes), Some(ng_binding)) = (block_nodes.ngram, block_slot.ngram()) {
            let ng_scope = WeightScope::TargetSublayer(SublayerIndex {
                block: block_idx as u32,
                sublayer: (decoder_block.sublayers.len().saturating_sub(1)) as u32,
            });
            let key_w = weights.role(
                WeightRole {
                    scope: ng_scope,
                    kind: WeightKind::NGramKey,
                },
            )?;
            let val_w = weights.role(
                WeightRole {
                    scope: ng_scope,
                    kind: WeightKind::NGramValue,
                },
            )?;

            let rows_spec = compiled_ops::ngram_rows_spec(ng_binding.rule, precision.clone());
            set_node(
                &mut slots,
                ng_nodes.rows,
                region.bound_entry::<entries::ngram_rows::Entry>(
                    &rows_spec,
                    Vec::new(),
                ),
            )?;

            let has_directory = weights.has_directory(block_idx, ng_scope);
            let lookup_spec = compiled_ops::stored_rows_spec(
                ng_binding.activation,
                ng_binding.table,
                has_directory,
                precision.clone(),
            );
            set_node(
                &mut slots,
                ng_nodes.lookup,
                region.bound_entry::<entries::stored_rows::Entry>(
                    &lookup_spec,
                    Vec::new(),
                ),
            )?;

            let key_proj_spec = key_w.project_rows(ng_binding.activation, Element::f32(), precision.clone());
            set_node(
                &mut slots,
                ng_nodes.project_key,
                region.bound_entry::<entries::project_rows::Entry>(
                    &key_proj_spec,
                    Vec::new(),
                ),
            )?;

            let val_proj_spec = val_w.project_rows(ng_binding.activation, Element::f32(), precision.clone());
            set_node(
                &mut slots,
                ng_nodes.project_value,
                region.bound_entry::<entries::project_rows::Entry>(
                    &val_proj_spec,
                    Vec::new(),
                ),
            )?;

            // Wire `ngram_gate` -> `ngram_inject` / `ngram_add` via elidable `scales`.
            let heads = ng_binding.rule.context * ng_binding.rule.heads_per_order;
            let scales_vid = alloc_vid(&mut next_vid);
            if let Some(gated_slot) = layout.scratch.ngram_gated {
                wire_to_scratch_slot.insert(scales_vid, gated_slot);
            }
            elidable_wire_tags.insert(
                scales_vid,
                ElidableWireTag::NGramScales {
                    heads,
                    width: ng_binding.width,
                    streams: ng_binding.streams,
                    hidden: ng_binding.hidden,
                },
            );
            let scales_bytes = rows.saturating_mul(2 * ng_binding.streams).saturating_mul(4);
            let shared_hidden = RegionPortWire::External {
                name: "shared_ng_hidden".to_owned(),
                is_mut: false,
                escaped_external: false,
                has_external_state_effect: false,
            };
            let shared_value = RegionPortWire::External {
                name: "shared_ng_value".to_owned(),
                is_mut: false,
                escaped_external: false,
                has_external_state_effect: false,
            };

            let gate_spec = compiled_ops::ngram_gate_spec(&ng_binding, precision.clone());
            set_node(
                &mut slots,
                ng_nodes.gate,
                region.bound_entry::<entries::ngram_gate::Entry>(
                    &gate_spec,
                    vec![
                        ("hidden".to_owned(), shared_hidden.clone()),
                        ("value".to_owned(), shared_value.clone()),
                        (
                            "scales".to_owned(),
                            RegionPortWire::Intermediate {
                                value_id: scales_vid,
                                is_producer: true,
                                byte_size: scales_bytes,
                                escaped_external: false,
                                has_implicit_or_inverse_consumer: false,
                                has_external_state_effect: false,
                            },
                        ),
                    ],
                ),
            )?;

            let apply_wires = vec![
                ("hidden".to_owned(), shared_hidden),
                ("value".to_owned(), shared_value),
                (
                    "scales".to_owned(),
                    RegionPortWire::Intermediate {
                        value_id: scales_vid,
                        is_producer: false,
                        byte_size: scales_bytes,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                ),
            ];
            if ng_binding.convolution.is_some() {
                let inj_spec = compiled_ops::ngram_inject_spec(&ng_binding, precision.clone());
                set_node(
                    &mut slots,
                    ng_nodes.apply,
                    region.bound_entry::<entries::ngram_inject::Entry>(
                        &inj_spec,
                        apply_wires,
                    ),
                )?;
            } else {
                let add_spec = compiled_ops::ngram_add_spec(precision.clone());
                set_node(
                    &mut slots,
                    ng_nodes.apply,
                    region.bound_entry::<entries::ngram_add::Entry>(
                        &add_spec,
                        apply_wires,
                    ),
                )?;
            }
        }
    }

    // 3. Exit HyperConnection mix + Readout & Sample
    if let Some(exit_mix) = layout.exit_stream_mix {
        let exit_site = plan
            .blocks()
            .iter()
            .find_map(|b| match b.block_streams() {
                Some(BlockStreams::LowRank(sb)) => sb.entries().exit,
                _ => None,
            })
            .ok_or_else(|| {
                StepGraphError::DispatchFailed(
                    "exit_stream_mix missing LowRank exit_streams plan".into(),
                )
            })?;
        record_stream_mix(
            &region,
            &mut slots,
            &mut next_vid,
            &mut elidable_wire_tags,
            exit_mix,
            exit_site,
            rows,
            act_bytes,
            hc_streams,
            hc_rank,
            precision,
            None,
        )?;
    }

    if let Some(collapse_node) = layout.exit_stream_collapse {
        let sk_exit = plan
            .blocks()
            .iter()
            .find_map(|b| match b.block_streams() {
                Some(BlockStreams::Sinkhorn(sk)) => Some(sk.exit),
                _ => None,
            })
            .ok_or_else(|| {
                StepGraphError::DispatchFailed(
                    "exit_stream_collapse missing Sinkhorn exit plan".into(),
                )
            })?;
        let collapse_spec = compiled_ops::stream_collapse_spec(sk_exit, precision.clone());
        set_node(
            &mut slots,
            collapse_node,
            region.bound_entry::<entries::stream_collapse::Entry>(
                &collapse_spec,
                Vec::new(),
            ),
        )?;
    }

    if let Some(readout_sample) = layout.readout_sample {
        let readout_binding = plan.readout();
        let has_norm = readout_norm(&decoder.exit.norm)?.is_some();
        let softcap = decoder.exit.softcap.map(|s| s as f32);
        if let Some(feat_node) = readout_sample.features {
            let feat_spec = compiled_ops::readout_features_spec(
                plan.feature_layout(decoder.hidden).0,
                readout_binding.norm,
                has_norm && plan.residual_feature_width().is_none(),
                precision.clone(),
            );
            set_node(
                &mut slots,
                feat_node,
                region.bound_entry::<entries::readout_features_rows::Entry>(
                    &feat_spec,
                    Vec::new(),
                ),
            )?;
        }

        if let Some(head_nodes) = readout_sample.head {
            match head_nodes {
                ReadoutHeadStageNodes::Single(head_node) => match plan.readout().head {
                    crate::ReadoutHead::Packed { .. } => {
                        let head_spec = compiled_ops::readout_head_spec_from_binding(
                            &readout_binding,
                            has_norm,
                            softcap,
                            precision.clone(),
                        );
                        set_node(
                            &mut slots,
                            head_node,
                            region.bound_entry::<entries::readout_head_rows::Entry>(
                                &head_spec,
                                Vec::new(),
                            ),
                        )?;
                    }
                    crate::ReadoutHead::Qualified { .. } => {
                        let planes_spec = compiled_ops::readout_planes_spec(
                            readout_binding.activation,
                            readout_binding.norm,
                            has_norm,
                            softcap,
                            precision.clone(),
                        );
                        set_node(
                            &mut slots,
                            head_node,
                            region.bound_entry::<entries::readout_planes_rows::Entry>(
                                &planes_spec,
                                Vec::new(),
                            ),
                        )?;
                    }
                },
                ReadoutHeadStageNodes::Certified {
                    top: top_node,
                    refine: refine_node,
                    exact: exact_node,
                } => {
                    let top_spec = compiled_ops::readout_top_spec(
                        readout_binding.activation,
                        readout_binding.norm,
                        has_norm,
                        has_mask,
                        softcap,
                        precision.clone(),
                    );
                    set_node(
                        &mut slots,
                        top_node,
                        region.bound_entry::<entries::readout_top_rows::Entry>(
                            &top_spec,
                            Vec::new(),
                        ),
                    )?;
                    let refine_spec = compiled_ops::readout_refine_spec(
                        readout_binding.activation,
                        has_mask,
                        softcap,
                        precision.clone(),
                    );
                    set_node(
                        &mut slots,
                        refine_node,
                        region.bound_entry::<entries::readout_refine_rows::Entry>(
                            &refine_spec,
                            Vec::new(),
                        ),
                    )?;
                    let exact_spec = compiled_ops::readout_exact_spec(
                        readout_binding.activation,
                        has_mask,
                        softcap,
                        precision.clone(),
                    );
                    set_node(
                        &mut slots,
                        exact_node,
                        region.bound_entry::<entries::readout_exact_rows::Entry>(
                            &exact_spec,
                            Vec::new(),
                        ),
                    )?;
                }
            }
        }

/// Out-of-place Seismic selection-shaping kernel (`logits_in -> logits_out`)
/// that preserves raw `OutputLogits` untouched while gathering `select_rows`
/// and applying penalties (repetition, presence, frequency), temperature
/// scaling (`1 / T`), top-k, min-p, and top-p in specification order.
const SHAPE_SELECTION_ROWS_SOURCE: &str = r#"
exact fn shape_selection_rows<dim O, dim SX, dim V, dim HN>(
    logits_in:   &[O, V] f32,
    select_rows: &[SX] Index<O>,
    params:      &[SX, 8] f32,
    history:     &[SX, HN] Option<Index<V>>,
    logits_out:  &mut [SX, V] f32,
) {
    par for row in 0..SX {
        let src_row = select_rows[row];
        let temperature = params[row, 0];
        let top_k = u32(params[row, 1]);
        let top_p = params[row, 2];
        let min_p = params[row, 3];
        let repetition = params[row, 4];
        let presence = params[row, 5];
        let frequency = params[row, 6];

        par for token in 0..V {
            let count: u32 = reduce(Sum) for h in 0..HN {
                if let Some(ht) = history[row, h] {
                    if ht == token { 1u32 } else { 0u32 }
                } else {
                    0u32
                }
            };
            let raw = logits_in[src_row, token];
            let penalized = if count > 0u32 {
                let rep = if raw < 0.0 { raw * repetition } else { raw / repetition };
                rep - presence - frequency * f32(count)
            } else {
                raw
            };
            logits_out[row, token] = if temperature > 0.0 {
                penalized / temperature
            } else {
                penalized
            };
        }

        if temperature > 0.0 {
            if top_k > 0u32 {
                let row_max: f32 = reduce(Max) for token in 0..V { logits_out[row, token] };
                let row_min: f32 = reduce(Min) for token in 0..V {
                    let v = logits_out[row, token];
                    if v > -inf { v } else { row_max }
                };
                let lo = row_min;
                let hi = row_max;
                for step in 0..32 {
                    let mid = 0.5 * (lo + hi);
                    let greater: u32 = reduce(Sum) for other in 0..V {
                        if logits_out[row, other] > mid { 1u32 } else { 0u32 }
                    };
                    if greater < top_k {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                par for token in 0..V {
                    let value = logits_out[row, token];
                    if value == value && value < hi {
                        logits_out[row, token] = -inf;
                    }
                }
            }
            if min_p > 0.0 {
                let maximum: f32 = reduce(Max) for token in 0..V { logits_out[row, token] };
                par for token in 0..V {
                    if exp(logits_out[row, token] - maximum) < min_p {
                        logits_out[row, token] = -inf;
                    }
                }
            }
            if top_p < 1.0 {
                let row_max: f32 = reduce(Max) for token in 0..V { logits_out[row, token] };
                let row_min: f32 = reduce(Min) for token in 0..V {
                    let v = logits_out[row, token];
                    if v > -inf { v } else { row_max }
                };
                let denominator: f32 = reduce(Sum) for token in 0..V {
                    exp(logits_out[row, token] - row_max)
                };
                let degenerate: bool = reduce(Or) for token in 0..V {
                    let mass = exp(logits_out[row, token] - row_max) / denominator;
                    !(mass == mass)
                };
                if !degenerate {
                    let lo = row_min;
                    let hi = row_max;
                    for step in 0..32 {
                        let mid = 0.5 * (lo + hi);
                        let above: f32 = reduce(Sum) for other in 0..V {
                            let v = logits_out[row, other];
                            if v > mid {
                                exp(v - row_max) / denominator
                            } else {
                                0.0
                            }
                        };
                        if above < top_p {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    par for token in 0..V {
                        let value = logits_out[row, token];
                        if 0.0 >= top_p || (value == value && value < hi) {
                            logits_out[row, token] = -inf;
                        }
                    }
                }
            }
        }
    }
}
"#;

fn make_shape_selection_region_spec(
    precision: PrecisionContract,
) -> RegionEntrySourceSpec {
    let entry_spec = RegionEntrySourceSpec {
        source: SHAPE_SELECTION_ROWS_SOURCE,
        entry_name: "shape_selection_rows".to_owned(),
        bindings: Default::default(),
        precision,
        port_wires: Vec::new(),
        barrier_flags: derive_entry_barrier_flags(
            SHAPE_SELECTION_ROWS_SOURCE,
            "shape_selection_rows",
            &[],
        ),
        shared_input_key: None,
        parallel_domain: ParallelDomainSummary::default(),
        resource_estimate: EntryResourceEstimate::default(),
    };
    entry_spec
}

        let vocab_dim = u32::try_from(decoder.active_vocabulary())
            .ok()
            .filter(|&v| v > 0);
        let history_dim = u32::try_from(HISTORY_WIDTH).ok().filter(|&h| h > 0);
        // Single-row classes (`rows == 1`) mathematically force `O = SX = 1`;
        // multi-row workloads resolve live `O`/`SX` via `resolve_target_entries`.
        let fixed_single_row = (rows == 1).then_some(1u32);

        if let Some(shape_node) = layout.readout_shape_node {
            let mut shape_op = make_shape_selection_region_spec(precision.clone());
            if let Some(r) = fixed_single_row {
                shape_op.bindings.known_dims.insert("O".into(), r);
                shape_op.bindings.known_dims.insert("SX".into(), r);
            }
            if let Some(v) = vocab_dim {
                shape_op.bindings.known_dims.insert("V".into(), v);
            }
            if let Some(hn) = history_dim {
                shape_op.bindings.known_dims.insert("HN".into(), hn);
            }
            set_node(&mut slots, shape_node, shape_op)?;
        }

        if let Some(sample_node) = readout_sample.sample {
            let mut op = if layout.selection_mode == SelectionMode::RankMax {
                let mut entry = region.bound_entry::<entries::rank_max::Entry>(
                    &compiled_ops::rank_max_spec(),
                    Vec::new(),
                );
                if let Some(r) = fixed_single_row {
                    entry.bindings.known_dims.insert("M".into(), r);
                }
                entry
            } else {
                let mut entry = region.bound_entry::<entries::sample_rows::Entry>(
                    &compiled_ops::sample_rows_spec(has_mask, precision.clone()),
                    Vec::new(),
                );
                if let Some(r) = fixed_single_row {
                    entry.bindings.known_dims.insert("SX".into(), r);
                }
                entry
            };
            if let Some(v) = vocab_dim {
                op.bindings.known_dims.insert("V".into(), v);
            }
            set_node(&mut slots, sample_node, op)?;
        }
    }

    for reduction in &layout.reductions {
        if let Some(spec) = &mut slots[reduction.after.0 as usize] {
            spec.barrier_flags.has_collective = true;
        }
    }
    let mut entry_specs = Vec::with_capacity(total_nodes);
    for (idx, maybe) in slots.into_iter().enumerate() {
        let spec = maybe.ok_or_else(|| {
            StepGraphError::DispatchFailed(format!(
                "build_target_region_specs missing RegionEntrySourceSpec for StepNodeId({idx})"
            ))
        })?;
        entry_specs.push(spec);
    }

    let mut required_scratch_slots: HashSet<ScratchSlotId> = HashSet::new();
    for (vid, tag) in &elidable_wire_tags {
        if required_backings.contains(tag) {
            if let Some(&slot) = wire_to_scratch_slot.get(vid) {
                required_scratch_slots.insert(slot);
            }
        }
    }
    if let Some(qkv_slot) = layout.scratch.qkv {
        let has_non_wired_qkv = layout.blocks.iter().any(|b| match b.mixer {
            MixerStageNodes::Attention(_)
            | MixerStageNodes::BlockAttention(_)
            | MixerStageNodes::StateSpace(_) => true,
            MixerStageNodes::Recurrent(rec) => rec.expand.is_some(),
            MixerStageNodes::ShortConv(_) => false,
        });
        if has_non_wired_qkv {
            required_scratch_slots.insert(qkv_slot);
        }
    }
    if let Some(ffn_slot) = layout.scratch.ffn_inter {
        let has_non_wired_ffn = layout.blocks.iter().any(|b| match b.ffn {
            Some(FfnStageNodes::Parallel(_)) => true,
            Some(FfnStageNodes::Routed(r)) => r.shared_expand.is_some(),
            Some(FfnStageNodes::GeneralRouted(gr)) => {
                gr.shared_expand.is_some() || gr.latent_down.is_some()
            }
            Some(FfnStageNodes::Dense(_)) | None => false,
        });
        if has_non_wired_ffn {
            required_scratch_slots.insert(ffn_slot);
        }
    }
    wire_to_scratch_slot.retain(|_, slot| !required_scratch_slots.contains(slot));
    elidable_wire_tags.retain(|_, tag| !required_backings.contains(tag));
    Ok(TargetRegionSpecs {
        entry_specs,
        wire_to_scratch_slot,
        elidable_wire_tags,
    })
}

#[cfg(test)]
mod streamed_moe_tests {
    use super::*;

    fn f32_slice_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn open_cpu_device() -> seismic::Device {
        let devices = seismic::Devices::discover(&[]).expect("discover devices");
        devices
            .open_backend(seismic::BackendName::Cpu)
            .expect("open CPU device")
    }

    #[test]
    fn grouped_landing_uses_final_slots_and_clears_inactive_experts() {
        use entries::routed_group_sources;
        use seismic::kernel::CertifiedTensor;

        let device = open_cpu_device();
        let charges = Charges::tally(&device);
        let remap = device
            .prepare_kernel::<routed_group_sources::Entry>(&routed_group_sources::Spec {
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let routes = Tensor::from_host(
            &charges, Element::u32(), &[2, 3], &u32_bytes(&[4, 1, 0, 1, 3, 4]),
        ).unwrap();
        let mut owned = Tensor::zeros(&charges, Element::i32(), &[2, 3]).unwrap();
        let mut placement = Tensor::zeros(&charges, Element::i32(), &[5]).unwrap();
        // A landed bank record, a pinned host-tier record and two nonlocal
        // choices. Repeat with no owned choices on the very same buffers.
        for (slots, expected_ids, expected_placement) in [
            ([2, -3, -1, -3, -1, 2], [4, 1, -1, 1, -1, 4], [-1, -3, -1, -1, 2]),
            ([-1; 6], [-1; 6], [-1; 5]),
        ] {
            let sources = Tensor::from_host(
                &charges, Element::i32(), &[2, 3], &i32_bytes(&slots),
            ).unwrap();
            remap.dispatch_with_dims(
                &routed_group_sources::Args {
                    routes: CertifiedTensor::host(&routes),
                    sources: CertifiedTensor::host(&sources),
                    owned: &mut owned,
                    placement: &mut placement,
                },
                &Default::default(),
                &[("R", 3), ("TR", 2)],
            ).unwrap();
            assert_eq!(owned.read_to_host().unwrap(), i32_bytes(&expected_ids));
            assert_eq!(placement.read_to_host().unwrap(), i32_bytes(&expected_placement));
        }
    }

    #[test]
    fn placement_replay_preserves_pinned_hits_and_noncontiguous_tier_indices() {
        let device = open_cpu_device();
        let charges = Charges::tally(&device);
        let mut dst = Tensor::upload(&charges, Element::i32(), &[6]).expect("upload placement");
        // Bank slot 5 has been reused. Only the current owner may read it.
        // Tier capacity is independent of expert count.
        let mut snapshot = crate::experts::BankPlacementSnapshot {
            held_slots: vec![vec![None, Some(5), None, None, None, Some(15)]],
            tier_slots: vec![vec![Some(1500), Some(10), Some(2047), None, Some(0), None]],
        };
        let mut replay = |snapshot: &crate::experts::BankPlacementSnapshot, expected: [i32; 6]| {
            let got = snapshot.encode_layer(0, 6, 16, Some(2048)).unwrap();
            assert_eq!(got, expected);
            let bytes = i32_bytes(&got);
            dst.write_from_host(&bytes).expect("write placement");
            seismic::kernel::record_host_tensor_shadow(&dst, &bytes);
            assert_eq!(dst.read_to_host().expect("read refreshed placement"), bytes);
        };
        replay(&snapshot, [-1502, 5, -2049, -1, -2, 15]);
        snapshot.held_slots[0][0] = Some(2);
        snapshot.held_slots[0][5] = None;
        replay(&snapshot, [2, 5, -2049, -1, -2, -1]);
        assert!(snapshot.encode_layer(0, 6, 5, Some(2048)).is_err());
        assert!(snapshot.encode_layer(0, 6, 16, Some(2047)).is_err());
        assert!(snapshot.encode_layer(0, 5, 16, Some(2048)).is_err());
        assert!(snapshot.encode_layer(1, 6, 16, Some(2048)).is_err());
    }

    /// Witness test for Astra `mr7h4q`: `routed_gate_up` with `E != R`
    /// (`E = 128` logical experts, `R = 16` physical bank slots), non-identity
    /// placement (`route = 127 -> Bank(3)`), per-expert scales (`gate_scale[127]`,
    /// `up_scale[127]`), and slot reuse.
    #[test]
    fn routed_gate_up_separates_logical_e_from_bank_slots_r() {
        let device = open_cpu_device();
        let charges = Charges::tally(&device);
        let spec = entries::routed_gate_up::Spec {
            act: entries::routed_gate_up::GluActivation::Silu,
            glu_limit: None,
            gate_cap: None,
            up_cap: None,
            a: Element::f32(),
            egw: Element::f32(),
            euw: Element::f32(),
            has_tier_gate: false,
            has_tier_up: false,
            has_gate_scale: true,
            has_up_scale: true,
            precision: PrecisionContract::default(),
        };
        let (m, h, e, r, k, f) = (1u64, 4u64, 128u64, 16u64, 1u64, 2u64);
        let norm_t = Tensor::from_host(
            &charges,
            Element::f32(),
            &[m, h],
            &f32_slice_bytes(&[1.0f32, 1.0, 1.0, 1.0]),
        )
        .expect("normalized");
        // Logical route = 127 (>= R=16!), mapped to physical Bank(3).
        let routes_t =
            Tensor::from_host(&charges, Element::u32(), &[m, k], &i32_bytes(&[127]))
                .expect("routes");
        seismic::kernel::record_host_tensor_shadow(&routes_t, &i32_bytes(&[127]));
        let sources_t =
            Tensor::from_host(&charges, Element::i32(), &[m, k], &i32_bytes(&[3]))
                .expect("sources");
        seismic::kernel::record_host_tensor_shadow(&sources_t, &i32_bytes(&[3]));

        // Only bank slot 3 has non-zero weights (1.0 for gate, 2.0 for up);
        // all other slots have poison values.
        let mut gate_w = vec![-99.0f32; (r * f * h) as usize];
        let mut up_w = vec![-99.0f32; (r * f * h) as usize];
        for fi in 0..f as usize {
            for ki in 0..h as usize {
                let idx = (3 * f as usize + fi) * h as usize + ki;
                gate_w[idx] = 0.25; // dot with [1,1,1,1] = 1.0
                up_w[idx] = 0.5; // dot with [1,1,1,1] = 2.0
            }
        }
        let eg_t = Tensor::from_host(
            &charges,
            Element::f32(),
            &[r, f, h],
            &f32_slice_bytes(&gate_w),
        )
        .expect("expert_gate");
        let eu_t = Tensor::from_host(
            &charges,
            Element::f32(),
            &[r, f, h],
            &f32_slice_bytes(&up_w),
        )
        .expect("expert_up");

        // Per-expert scales of length E=128: index 3 has poison (-77.0), index 127 has (2.0, 3.0).
        let mut g_scales = vec![-77.0f32; e as usize];
        let mut u_scales = vec![-77.0f32; e as usize];
        g_scales[127] = 2.0; // g = 1.0 * 2.0 = 2.0
        u_scales[127] = 3.0; // u = 2.0 * 3.0 = 6.0
        let gs_t = Tensor::from_host(
            &charges,
            Element::f32(),
            &[e],
            &f32_slice_bytes(&g_scales),
        )
        .expect("gate_scale");
        let us_t = Tensor::from_host(
            &charges,
            Element::f32(),
            &[e],
            &f32_slice_bytes(&u_scales),
        )
        .expect("up_scale");
        let prod_t = Tensor::zeros(&charges, Element::f32(), &[m, k, f]).expect("product");

        let kernel = device
            .prepare_kernel_with_regime::<entries::routed_gate_up::Entry>(&spec, RowRegime::Decode)
            .expect("prepare routed_gate_up");
        let mut enc = DispatchEncoder::with_capacity(12, 0);
        enc.push_dim("E", e);
        enc.push_dim("TR", 0);
        enc.push_tensor("normalized", &norm_t, false);
        enc.push_tensor("routes", &routes_t, false);
        enc.push_tensor("sources", &sources_t, false);
        enc.push_tensor("expert_gate", &eg_t, false);
        enc.push_tensor("expert_up", &eu_t, false);
        enc.push_opt_tensor("tier_gate", None, false);
        enc.push_opt_tensor("tier_up", None, false);
        enc.push_opt_tensor("gate_scale", Some(&gs_t), false);
        enc.push_opt_tensor("up_scale", Some(&us_t), false);
        enc.push_tensor("product", &prod_t, true);

        let pending = seismic::step::enqueue(&device, &kernel.bind_encoded(&enc).unwrap(), enc)
        .expect("launch routed_gate_up");
        pending.wait().expect("wait routed_gate_up");

        let out_bytes = prod_t.read_to_host().expect("read product");
        let out_vals: Vec<f32> = out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let expected = (2.0f32 / (1.0 + (-2.0f32).exp())) * 6.0;
        for &v in &out_vals {
            assert!(
                (v - expected).abs() < 1e-4,
                "expected {expected} (gate_scale[127]=2, up_scale[127]=3, bank slot 3), got {v}"
            );
        }
    }

    /// End-to-end witness for Astra `m2sqkm` + `md42aa`:
    /// 1. Forced file-only miss (`placement[top] = -1`) -> `routed_route_streamed`
    ///    writes `InFlight(epoch=1)` via `StoreReleaseU64` to the single
    ///    authoritative host-mapped header backing, immediately visible to host
    ///    `file_ring.instance().load_header(slot)` on the exact same bytes.
    /// 2. Host lands the missed expert into a physical bank slot, updates
    ///    `sources`, and publishes `Ready(epoch=1, complete=true)` on those same
    ///    mapped bytes.
    /// 3. `routed_gate_up` + `dense_expand` + `routed_output_streamed` produces
    ///    exact output matching resident `routed_route -> routed_expand -> routed_output`.
    /// 4. Host completes/retires/reclaims -> mapped header resets to `Free (0)` ->
    ///    second epoch (`epoch=2`) signals cleanly on the same ring.
    #[test]
    fn routed_route_streamed_end_to_end_ring_miss_land_parity_and_second_epoch() {
        let device = open_cpu_device();
        let charges = Charges::tally(&device);
        let (m, h, e, k, s_bank, f, sf) = (1u64, 32u64, 8u64, 2u64, 4u64, 4u64, 4u64);

        // Residual = [1.0; H], norm = [1.0; H].
        let residual = Tensor::from_host(
            &charges,
            Element::f32(),
            &[m, h],
            &f32_slice_bytes(&vec![1.0f32; (m * h) as usize]),
        )
        .expect("residual");
        let residual_3d = Tensor::from_host(
            &charges,
            Element::f32(),
            &[m, 1, h],
            &f32_slice_bytes(&vec![1.0f32; (m * h) as usize]),
        )
        .expect("residual_3d");
        let norm = Tensor::from_host(
            &charges,
            Element::f32(),
            &[h],
            &f32_slice_bytes(&vec![1.0f32; h as usize]),
        )
        .expect("norm");

        // Router logits: expert 6 gets highest logit, expert 1 gets second highest.
        // Expert 6 is a file-only miss (`placement[6] = -1`), expert 1 is in Bank(2).
        let mut router_vals = vec![0.0f32; (e * h) as usize];
        for col in 0..h as usize {
            router_vals[6 * h as usize + col] = 0.10; // logit = 3.2
            router_vals[1 * h as usize + col] = 0.05; // logit = 1.6
        }
        let router = Tensor::from_host(
            &charges,
            Element::f32(),
            &[e, h],
            &f32_slice_bytes(&router_vals),
        )
        .expect("router");
        let shared_router = Tensor::from_host(
            &charges,
            Element::f32(),
            &[h],
            &f32_slice_bytes(&vec![0.02f32; h as usize]),
        )
        .expect("shared_router");

        // Resident full expert weights `[E, F, H]` / `[E, H, F]` and shared weights.
        let mut res_eg = vec![0.0f32; (e * f * h) as usize];
        let mut res_eu = vec![0.0f32; (e * f * h) as usize];
        let mut res_ed = vec![0.0f32; (e * h * f) as usize];
        for exp in 0..e as usize {
            let v_g = 0.01 * (exp as f32 + 1.0);
            let v_u = 0.02 * (exp as f32 + 1.0);
            let v_d = 0.03 * (exp as f32 + 1.0);
            for fi in 0..f as usize {
                for hi in 0..h as usize {
                    res_eg[(exp * f as usize + fi) * h as usize + hi] = v_g;
                    res_eu[(exp * f as usize + fi) * h as usize + hi] = v_u;
                    res_ed[(exp * h as usize + hi) * f as usize + fi] = v_d;
                }
            }
        }
        let res_eg_t = Tensor::from_host(&charges, Element::f32(), &[e, f, h], &f32_slice_bytes(&res_eg)).expect("res_eg");
        let res_eu_t = Tensor::from_host(&charges, Element::f32(), &[e, f, h], &f32_slice_bytes(&res_eu)).expect("res_eu");
        let res_ed_t = Tensor::from_host(&charges, Element::f32(), &[e, h, f], &f32_slice_bytes(&res_ed)).expect("res_ed");
        let sg_t = Tensor::from_host(&charges, Element::f32(), &[sf, h], &f32_slice_bytes(&vec![0.04f32; (sf * h) as usize])).expect("sg");
        let su_t = Tensor::from_host(&charges, Element::f32(), &[sf, h], &f32_slice_bytes(&vec![0.05f32; (sf * h) as usize])).expect("su");
        let sd_t = Tensor::from_host(&charges, Element::f32(), &[h, sf], &f32_slice_bytes(&vec![0.06f32; (h * sf) as usize])).expect("sd");
        let identity_rows = Tensor::from_host(&charges, Element::u32(), &[m], &0u32.to_le_bytes()).expect("id_rows");
        seismic::kernel::record_host_tensor_shadow(&identity_rows, &0u32.to_le_bytes());
        seismic::kernel::certify_host_indices_u32(&identity_rows, &[0], m, None).expect("certify id_rows");

        // --- Reference resident path: routed_route -> routed_expand -> routed_output ---
        let r_norm = Tensor::zeros(&charges, Element::f32(), &[m, h]).expect("r_norm");
        let r_routes = Tensor::zeros(&charges, Element::u32(), &[m, k]).expect("r_routes");
        let r_scores = Tensor::zeros(&charges, Element::f32(), &[m, k]).expect("r_scores");
        let r_coeff = Tensor::zeros(&charges, Element::f32(), &[m]).expect("r_coeff");
        let r_exp_prod = Tensor::zeros(&charges, Element::f32(), &[m, k, f]).expect("r_exp_prod");
        let r_sh_prod = Tensor::zeros(&charges, Element::f32(), &[m, sf]).expect("r_sh_prod");
        let r_out = Tensor::zeros(&charges, Element::f32(), &[m, 1, h]).expect("r_out");

        let route_ref_k = device
            .prepare_kernel_with_regime::<entries::routed_route::Entry>(
                &entries::routed_route::Spec {
                    k: u32::try_from(k).unwrap(),
                    normalize: true,
                    a: Element::f32(),
                    nw: Element::f32(),
                    rw: Element::f32(),
                    srw: Element::f32(),
                    has_norm: true,
                    has_expert_scale: false,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_route");
        let mut enc = DispatchEncoder::with_capacity(10, 0);
        enc.push_tensor("residual", &residual, false);
        enc.push_opt_tensor("norm", Some(&norm), false);
        enc.push_tensor("router", &router, false);
        enc.push_tensor("shared_router", &shared_router, false);
        enc.push_opt_tensor("expert_scale", None, false);
        enc.push_scalar_f32("eps", 1e-6);
        enc.push_tensor("normalized", &r_norm, true);
        enc.push_tensor("routes", &r_routes, true);
        enc.push_tensor("scores", &r_scores, true);
        enc.push_tensor("coefficient", &r_coeff, true);
        seismic::step::enqueue(&device, &route_ref_k.bind_encoded(&enc).unwrap(), enc)
            .expect("run routed_route")
            .wait()
            .expect("wait routed_route");

        let expand_ref_k = device
            .prepare_kernel_with_regime::<entries::routed_expand::Entry>(
                &entries::routed_expand::Spec {
                    a: Element::f32(),
                    egw: Element::f32(),
                    euw: Element::f32(),
                    sgw: Element::f32(),
                    suw: Element::f32(),
                    has_gate_scale: false,
                    has_up_scale: false,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_expand");
        let mut enc = DispatchEncoder::with_capacity(10, 0);
        enc.push_tensor("normalized", &r_norm, false);
        enc.push_tensor("routes", &r_routes, false);
        enc.push_tensor("expert_gate", &res_eg_t, false);
        enc.push_tensor("expert_up", &res_eu_t, false);
        enc.push_tensor("shared_gate", &sg_t, false);
        enc.push_tensor("shared_up", &su_t, false);
        enc.push_opt_tensor("gate_scale", None, false);
        enc.push_opt_tensor("up_scale", None, false);
        enc.push_tensor("expert_product", &r_exp_prod, true);
        enc.push_tensor("shared_product", &r_sh_prod, true);
        seismic::step::enqueue(&device, &expand_ref_k.bind_encoded(&enc).unwrap(), enc)
            .expect("run routed_expand")
            .wait()
            .expect("wait routed_expand");

        let out_ref_k = device
            .prepare_kernel_with_regime::<entries::routed_output::Entry>(
                &entries::routed_output::Spec {
                    a: Element::f32(),
                    edw: Element::f32(),
                    sdw: Element::f32(),
                    has_inject: false,
                    has_tier_down: false,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_output");
        let mut enc = DispatchEncoder::with_capacity(12, 0);
        enc.push_dim("TR", 0);
        enc.push_tensor("residual", &residual_3d, false);
        enc.push_opt_tensor("inject", None, false);
        enc.push_tensor("expert_product", &r_exp_prod, false);
        enc.push_tensor("shared_product", &r_sh_prod, false);
        let r_sources = resident_sources(&r_routes);
        enc.push_tensor("sources", &r_sources, false);
        enc.push_tensor("scores", &r_scores, false);
        enc.push_tensor("coefficient", &r_coeff, false);
        enc.push_tensor("expert_down", &res_ed_t, false);
        enc.push_opt_tensor("tier_down", None, false);
        enc.push_tensor("shared_down", &sd_t, false);
        enc.push_tensor("out", &r_out, true);
        seismic::step::enqueue(&device, &out_ref_k.bind_encoded(&enc).unwrap(), enc)
            .expect("run routed_output")
            .wait()
            .expect("wait routed_output");
        let ref_out_vals: Vec<f32> = r_out
            .read_to_host()
            .expect("read ref out")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        // --- Streamed path: placement has expert 1 in Bank(2), expert 6 Absent (-1)! ---
        let placement_vals = vec![-1i32, 2, -1, -1, -1, -1, -1, -1];
        let placement = Tensor::from_host(&charges, Element::i32(), &[e], &i32_bytes(&placement_vals)).expect("placement");
        seismic::kernel::record_host_tensor_shadow(&placement, &i32_bytes(&placement_vals));
        let s_norm = Tensor::zeros(&charges, Element::f32(), &[m, h]).expect("s_norm");
        let s_routes = Tensor::zeros(&charges, Element::u32(), &[m, k]).expect("s_routes");
        let s_scores = Tensor::zeros(&charges, Element::f32(), &[m, k]).expect("s_scores");
        let s_coeff = Tensor::zeros(&charges, Element::f32(), &[m]).expect("s_coeff");
        let s_sources = Tensor::zeros(&charges, Element::i32(), &[m, k]).expect("s_sources");

        // Bank initially holds expert 1 at slot 2; slot 3 will receive landed expert 6.
        let mut bank_eg = vec![-99.0f32; (s_bank * f * h) as usize];
        let mut bank_eu = vec![-99.0f32; (s_bank * f * h) as usize];
        let mut bank_ed = vec![-99.0f32; (s_bank * h * f) as usize];
        let copy_expert = |src_eg: &[f32], src_eu: &[f32], src_ed: &[f32], dst_eg: &mut [f32], dst_eu: &mut [f32], dst_ed: &mut [f32], exp: usize, slot: usize| {
            let fh = (f * h) as usize;
            dst_eg[slot * fh..(slot + 1) * fh].copy_from_slice(&src_eg[exp * fh..(exp + 1) * fh]);
            dst_eu[slot * fh..(slot + 1) * fh].copy_from_slice(&src_eu[exp * fh..(exp + 1) * fh]);
            dst_ed[slot * fh..(slot + 1) * fh].copy_from_slice(&src_ed[exp * fh..(exp + 1) * fh]);
        };
        copy_expert(&res_eg, &res_eu, &res_ed, &mut bank_eg, &mut bank_eu, &mut bank_ed, 1, 2);

        // Single-slot ring so epoch 2 reuses physical record 0 after reclaim!
        let rings = crate::experts::stream_ring::ExpertTransportRings::new(1);
        let file_ring = rings.ring(crate::experts::stream_ring::RingKind::FileLanding);
        let (lease1, _) = file_ring
            .instance()
            .reserve_device_signal(Vec::new())
            .expect("reserve epoch 1");
        let key1 = lease1.key();
        assert_eq!(key1.physical_record, 0);
        assert_eq!(key1.epoch, 1);

        let route_streamed_k = device
            .prepare_kernel_with_regime::<entries::routed_route_streamed::Entry>(
                &entries::routed_route_streamed::Spec {
                    k: u32::try_from(k).unwrap(),
                    has_forced_routes: false,
                    normalize: true,
                    has_expert_scale: false,
                    a: Element::f32(),
                    nw: Element::f32(),
                    rw: Element::f32(),
                    srw: Element::f32(),
                    sg: Element::f32(),
                    su: Element::f32(),
                    sd: Element::f32(),
                    has_norm: true,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_route_streamed");

        let mut enc = DispatchEncoder::with_capacity(22, 0);
        enc.push_dim("S", s_bank);
        enc.push_dim("TR", 0);
        enc.push_dim("FLIGHT", u64::from(file_ring.record_count()));
        enc.push_dim("LANES", 1);
        enc.push_dim("L", 1);
        enc.push_dim("V", 8);
        enc.push_dim("F", f);
        enc.push_tensor("residual", &residual, false);
        enc.push_opt_tensor("norm", Some(&norm), false);
        enc.push_tensor("router", &router, false);
        enc.push_tensor("shared_router", &shared_router, false);
        enc.push_opt_tensor("expert_scale", None, false);
        enc.push_scalar_u32("e_start", 0);
        enc.push_scalar_u32("e_end", placement.extents()[0] as u32);
        enc.push_opt_tensor("forced_routes", None, false);
        enc.push_tensor("placement", &placement, false);
        enc.push_ring("file_ring", &file_ring);
        enc.push_scalar_u32("slot", key1.physical_record);
        enc.push_scalar_u32("lane", 0);
        enc.push_scalar_u64("epoch", key1.epoch);
        enc.push_scalar_f32("eps", 1e-6);
        enc.push_tensor("normalized", &s_norm, true);
        enc.push_tensor("routes", &s_routes, true);
        enc.push_tensor("scores", &s_scores, true);
        enc.push_tensor("coefficient", &s_coeff, true);
        enc.push_tensor("sources", &s_sources, true);
        seismic::step::enqueue(&device, &route_streamed_k.bind_encoded(&enc).unwrap(), enc)
        .expect("run routed_route_streamed epoch 1")
        .wait()
        .expect("wait routed_route_streamed epoch 1");

        // 1. Verify GPU StoreReleaseU64 is visible to host load_header on the SAME mapped bytes!
        let hdr1 = file_ring
            .instance()
            .load_header(key1.physical_record)
            .expect("load_header epoch 1");
        assert_eq!(hdr1.epoch(), 1, "host must observe GPU-signaled epoch 1 on shared mapped bytes");
        assert_eq!(
            hdr1.state(),
            Some(seismic::kernel::ChannelRecordState::InFlight),
            "host must observe InFlight state written by GPU StoreReleaseU64"
        );

        // 2. Host lands missed expert 6 into physical bank slot 3, patches sources Absent -> Bank(3),
        //    and publishes Ready(complete=true) on those exact same mapped bytes.
        let mut src_vals: Vec<i32> = s_sources
            .read_to_host()
            .expect("read sources")
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!(
            src_vals.contains(&-1) && src_vals.contains(&2),
            "expected one Bank(2) hit and one Absent(-1) file-only miss, got {src_vals:?}"
        );
        for v in &mut src_vals {
            if *v == -1 {
                *v = 3; // Landed expert 6 into Bank(3)!
            }
        }
        copy_expert(&res_eg, &res_eu, &res_ed, &mut bank_eg, &mut bank_eu, &mut bank_ed, 6, 3);
        let bank_eg_t = Tensor::from_host(&charges, Element::f32(), &[s_bank, f, h], &f32_slice_bytes(&bank_eg)).expect("bank_eg");
        let bank_eu_t = Tensor::from_host(&charges, Element::f32(), &[s_bank, f, h], &f32_slice_bytes(&bank_eu)).expect("bank_eu");
        let bank_ed_t = Tensor::from_host(&charges, Element::f32(), &[s_bank, h, f], &f32_slice_bytes(&bank_ed)).expect("bank_ed");
        let landed_sources_t = Tensor::from_host(&charges, Element::i32(), &[m, k], &i32_bytes(&src_vals)).expect("landed_sources");
        seismic::kernel::record_host_tensor_shadow(&landed_sources_t, &i32_bytes(&src_vals));

        let ready_hdr = file_ring
            .instance()
            .publish_prefix(key1, 1, false, true)
            .expect("host publish_prefix Ready on same mapped bytes");
        assert_eq!(ready_hdr.state(), Some(seismic::kernel::ChannelRecordState::Ready));
        assert!(ready_hdr.is_complete());
        assert_eq!(
            file_ring.instance().load_header(key1.physical_record).unwrap(),
            ready_hdr
        );

        // 3. Execute streamed decode consumer: routed_gate_up + dense_expand + routed_output_streamed.
        let s_exp_prod = Tensor::zeros(&charges, Element::f32(), &[m, k, f]).expect("s_exp_prod");
        let s_sh_prod = Tensor::zeros(&charges, Element::f32(), &[m, sf]).expect("s_sh_prod");
        let s_out = Tensor::zeros(&charges, Element::f32(), &[m, 1, h]).expect("s_out");

        let gu_k = device
            .prepare_kernel_with_regime::<entries::routed_gate_up::Entry>(
                &entries::routed_gate_up::Spec {
                    act: entries::routed_gate_up::GluActivation::Silu,
                    glu_limit: None,
                    gate_cap: None,
                    up_cap: None,
                    a: Element::f32(),
                    egw: Element::f32(),
                    euw: Element::f32(),
                    has_tier_gate: false,
                    has_tier_up: false,
                    has_gate_scale: false,
                    has_up_scale: false,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_gate_up");
        let mut enc = DispatchEncoder::with_capacity(12, 0);
        enc.push_dim("E", e);
        enc.push_dim("TR", 0);
        enc.push_tensor("normalized", &s_norm, false);
        enc.push_tensor("routes", &s_routes, false);
        enc.push_tensor("sources", &landed_sources_t, false);
        enc.push_tensor("expert_gate", &bank_eg_t, false);
        enc.push_tensor("expert_up", &bank_eu_t, false);
        enc.push_opt_tensor("tier_gate", None, false);
        enc.push_opt_tensor("tier_up", None, false);
        enc.push_opt_tensor("gate_scale", None, false);
        enc.push_opt_tensor("up_scale", None, false);
        enc.push_tensor("product", &s_exp_prod, true);
        seismic::step::enqueue(&device, &gu_k.bind_encoded(&enc).unwrap(), enc)
            .expect("run routed_gate_up")
            .wait()
            .expect("wait routed_gate_up");

        let sh_k = device
            .prepare_kernel_with_regime::<entries::dense_expand::Entry>(
                &entries::dense_expand::Spec {
                    act: entries::dense_expand::GluActivation::Silu,
                    glu_limit: None,
                    gate_cap: None,
                    up_cap: None,
                    a: Element::f32(),
                    nw: Element::f32(),
                    gw: Element::f32(),
                    uw: Element::f32(),
                    has_norm: true,
                    has_gate_scale: false,
                    has_up_scale: false,
                    has_gate_bound: false,
                    has_up_bound: false,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare dense_expand");
        let mut enc = DispatchEncoder::with_capacity(11, 0);
        enc.push_tensor("residual", &residual, false);
        enc.push_opt_tensor("norm", Some(&norm), false);
        enc.push_tensor("gate_weight", &sg_t, false);
        enc.push_tensor("up_weight", &su_t, false);
        enc.push_tensor("out_rows", &identity_rows, false);
        enc.push_opt_tensor("gate_scale", None, false);
        enc.push_opt_tensor("up_scale", None, false);
        enc.push_opt_tensor("gate_bound", None, false);
        enc.push_opt_tensor("up_bound", None, false);
        enc.push_scalar_f32("eps", 1e-6);
        enc.push_tensor("out", &s_sh_prod, true);
        seismic::step::enqueue(&device, &sh_k.bind_encoded(&enc).unwrap(), enc)
            .expect("run dense_expand")
            .wait()
            .expect("wait dense_expand");

        let out_streamed_k = device
            .prepare_kernel_with_regime::<entries::routed_output_streamed::Entry>(
                &entries::routed_output_streamed::Spec {
                    a: Element::f32(),
                    edw: Element::f32(),
                    sdw: Element::f32(),
                    has_inject: false,
                    has_tier_down: false,
                    has_site_ticket: false,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_output_streamed");
        let mut enc = DispatchEncoder::with_capacity(12, 0);
        enc.push_dim("TR", 0);
        enc.push_tensor("residual", &residual_3d, false);
        enc.push_opt_tensor("inject", None, false);
        enc.push_tensor("expert_product", &s_exp_prod, false);
        enc.push_tensor("shared_product", &s_sh_prod, false);
        enc.push_tensor("sources", &landed_sources_t, false);
        enc.push_tensor("scores", &s_scores, false);
        enc.push_tensor("coefficient", &s_coeff, false);
        enc.push_tensor("expert_down", &bank_ed_t, false);
        enc.push_opt_tensor("tier_down", None, false);
        enc.push_tensor("shared_down", &sd_t, false);
        enc.push_opt_tensor("site_ticket", None, false);
        enc.push_tensor("out", &s_out, true);
        seismic::step::enqueue(&device, &out_streamed_k.bind_encoded(&enc).unwrap(), enc)
            .expect("run routed_output_streamed")
            .wait()
            .expect("wait routed_output_streamed");

        let streamed_out_vals: Vec<f32> = s_out
            .read_to_host()
            .expect("read streamed out")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (i, (&got, &exp)) in streamed_out_vals.iter().zip(ref_out_vals.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-4,
                "col {i}: streamed landed output {got} != resident reference {exp}"
            );
        }

        // 4. Retire + reclaim epoch 1 -> header resets to Free (0) -> reserve & signal epoch 2!
        assert_eq!(
            file_ring.instance().complete_device_signal(lease1),
            1
        );
        assert_eq!(
            file_ring.instance().load_header(key1.physical_record).unwrap().0,
            0,
            "reclaim must reset shared mapped header back to Free (0)"
        );

        let (lease2, _) = file_ring
            .instance()
            .reserve_device_signal(Vec::new())
            .expect("reserve epoch 2 on reclaimed slot 0");
        let key2 = lease2.key();
        assert_eq!(key2.physical_record, 0);
        assert_eq!(key2.epoch, 2);

        let mut enc = DispatchEncoder::with_capacity(22, 0);
        enc.push_dim("S", s_bank);
        enc.push_dim("TR", 0);
        enc.push_dim("FLIGHT", u64::from(file_ring.record_count()));
        enc.push_dim("LANES", 1);
        enc.push_dim("L", 1);
        enc.push_dim("V", 8);
        enc.push_dim("F", f);
        enc.push_tensor("residual", &residual, false);
        enc.push_opt_tensor("norm", Some(&norm), false);
        enc.push_tensor("router", &router, false);
        enc.push_tensor("shared_router", &shared_router, false);
        enc.push_opt_tensor("expert_scale", None, false);
        enc.push_scalar_u32("e_start", 0);
        enc.push_scalar_u32("e_end", placement.extents()[0] as u32);
        enc.push_opt_tensor("forced_routes", None, false);
        enc.push_tensor("placement", &placement, false);
        enc.push_ring("file_ring", &file_ring);
        enc.push_scalar_u32("slot", key2.physical_record);
        enc.push_scalar_u32("lane", 0);
        enc.push_scalar_u64("epoch", key2.epoch);
        enc.push_scalar_f32("eps", 1e-6);
        enc.push_tensor("normalized", &s_norm, true);
        enc.push_tensor("routes", &s_routes, true);
        enc.push_tensor("scores", &s_scores, true);
        enc.push_tensor("coefficient", &s_coeff, true);
        enc.push_tensor("sources", &s_sources, true);
        seismic::step::enqueue(&device, &route_streamed_k.bind_encoded(&enc).unwrap(), enc)
        .expect("run routed_route_streamed epoch 2")
        .wait()
        .expect("wait routed_route_streamed epoch 2");

        let hdr2 = file_ring
            .instance()
            .load_header(key2.physical_record)
            .expect("load_header epoch 2");
        assert_eq!(hdr2.epoch(), 2);
        assert_eq!(hdr2.state(), Some(seismic::kernel::ChannelRecordState::InFlight));
        assert_eq!(
            file_ring.instance().complete_device_signal(lease2),
            1
        );
    }

    #[test]
    fn unfenced_retirement_faults_a_live_epoch_before_joining_its_publisher() {
        use crate::experts::stream_ring::{ExpertTransportRings, RingKind};
        use crate::experts::transport::{ExpertTransport, SignalJob};
        use seismic::kernel::ChannelRecordState;
        use std::time::{Duration, Instant};

        let ring = ExpertTransportRings::new(1).ring(RingKind::FileLanding);
        let (lease, owner) = ring.instance().signal_record(0, Vec::new()).unwrap();
        let (entered, started) = std::sync::mpsc::channel();
        let publisher = ring.clone();
        let service = ExpertTransport::serve_signals(vec![SignalJob {
            ring: ring.clone(),
            key: lease.key(),
            work: SignalWork::File {
                ordered_stage: None,
                produce: Box::new(move |_| {
                    entered.send(()).unwrap();
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while publisher.instance().load_header(0).unwrap().state()
                        != Some(ChannelRecordState::Faulted)
                    {
                        assert!(Instant::now() < deadline);
                        std::thread::yield_now();
                    }
                    Ok((1, None))
                }),
            },
        }], 0);
        let guard = StepRingGuard {
            pending: vec![PendingRingSignal {
                ring: ring.clone(),
                lease,
                service: SignalService::Unbound,
            }],
            step_snapshot_pin: None,
            service: std::cell::OnceCell::from(service),
        };
        started.recv_timeout(Duration::from_secs(2)).unwrap();
        let failure = guard.finish(Err(crate::DeviceError::Lost("rank fence lost".into())));
        assert!(matches!(failure, Err(crate::DeviceError::Lost(reason))
            if reason.contains("rank fence lost") && reason.contains("file publication")));
        assert_eq!(ring.instance().load_header(0).unwrap().state(), Some(ChannelRecordState::Faulted));
        assert!(!owner.is_producer_drained());
        assert_eq!(ring.poll_reclaim(), 0);
        assert!(ring.instance().reserve_device_signal(Vec::new()).is_err());
    }

    #[test]
    fn drained_cancellation_joins_publisher_before_header_reuse() {
        use crate::experts::stream_ring::RingKind;
        use crate::experts::transport::{DestSlot, ExpertTransport, SignalJob};

        let transport = ExpertTransport::new_registry_only();
        let ring = transport.stream_rings().ring(RingKind::FileLanding);
        let (lease, _) = ring.instance().signal_record(0, Vec::new()).unwrap();
        let key = lease.key();
        let dest = DestSlot { group: 0, slot: 0 };
        let pin = transport.pin_step_snapshot(vec![dest]);
        let publisher = ring.clone();
        let reader = Arc::clone(&transport);
        let service = ExpertTransport::serve_signals(vec![SignalJob {
            ring: ring.clone(),
            key,
            work: SignalWork::File {
                ordered_stage: None,
                produce: Box::new(move |_| {
                    assert!(publisher.instance().signal_record(0, Vec::new()).is_err());
                    assert!(!reader.can_reuse_slot(dest));
                    Ok((1, None))
                }),
            },
        }], pin.step_id());
        let guard = StepRingGuard {
            pending: vec![PendingRingSignal {
                ring: ring.clone(),
                lease,
                service: SignalService::Unbound,
            }],
            step_snapshot_pin: Some(pin),
            service: std::cell::OnceCell::from(service),
        };
        guard.retire(LandingOutcome::Aborted).unwrap();
        assert!(transport.can_reuse_slot(dest));
        let (next, _) = ring.instance().signal_record(0, Vec::new()).unwrap();
        assert!(next.key().epoch > key.epoch);
        assert!(ring.instance().publish_prefix(key, 1, false, true).is_err());
        assert_eq!(
            ring.instance().load_header(0).unwrap().epoch(),
            next.key().epoch
        );
        assert_eq!(ring.instance().complete_device_signal(next), 1);
    }

    #[test]
    fn routed_land_inflight_step_drop_after_failed_gpu_quarantines_without_held_or_free() {
        use crate::experts::stream_ring::RingKind;
        use crate::experts::transport::{DestSlot, ExpertTransport, SignalJob};

        let transport = ExpertTransport::new_registry_only();
        let file_ring = transport.stream_rings().ring(RingKind::FileLanding);
        let (lease, owner) = file_ring
            .instance()
            .signal_record(0, Vec::new())
            .expect("signal FileLanding record");
        let key = lease.key();

        // Snapshot-pin slot 0 as held by this in-flight step.
        let slot0 = DestSlot { group: 0, slot: 0 };
        let step_snapshot_pin = transport.pin_step_snapshot(vec![slot0]);
        let file_service = ExpertTransport::serve_signals(vec![SignalJob {
            ring: file_ring.clone(),
            key,
            work: SignalWork::File { ordered_stage: None, produce: Box::new(|_| Ok((1, None))) },
        }], step_snapshot_pin.step_id());

        // Wait until the host service observes `InFlight` and publishes `Ready`.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while file_ring.instance().load_header(0).unwrap().state()
            != Some(seismic::kernel::ChannelRecordState::Ready)
        {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for FileLanding service to publish Ready"
            );
            std::thread::yield_now();
        }


        // Drop `InFlightStep` WITHOUT calling `wait()` while GPU completion fails!
        {
            let _in_flight = super::super::InFlightStep {
                step: None,
                stored_read_releases: super::super::StoredReadReleases(Vec::new()),
                _conditioning: Vec::new(),
                ring_guard: Some(StepRingGuard {
                    pending: vec![PendingRingSignal {
                        ring: file_ring.clone(),
                        lease,
                        service: SignalService::Unbound,
                    }],
                    step_snapshot_pin: Some(step_snapshot_pin),
                    service: std::cell::OnceCell::from(file_service),
                }),
                inject_gpu_wait_err: true,
            };
        }

        assert!(
            !transport.can_reuse_slot(slot0),
            "dropping InFlightStep after failed GPU wait must quarantine slot0 (never release to Free)"
        );

        assert!(!owner.is_producer_drained());
        assert_eq!(file_ring.poll_reclaim(), 0);
    }

    #[test]
    fn live_ring_signal_submission_fence_abort_and_overlap_isolation() {
        let reserve = |signal: &LiveRingSignal| {
            let mut guard = StepRingGuard {
                pending: Vec::new(),
                step_snapshot_pin: None,
                service: std::cell::OnceCell::new(),
            };
            signal.reserve(&mut guard)?;
            Ok::<_, StepGraphError>(guard)
        };
        let rings = crate::experts::stream_ring::ExpertTransportRings::new(1);
        let sig =
            LiveRingSignal::new(rings.ring(crate::experts::stream_ring::RingKind::FileLanding));
        let first = reserve(&sig).unwrap();
        assert_eq!(first.pending[0].key().epoch, 1);
        assert!(reserve(&sig).is_err());
        drop(first); // Failed preparation.
        assert_eq!(rings.pending_leases(), 0);

        let cancelled = reserve(&sig).unwrap();
        assert_eq!(cancelled.pending[0].key().epoch, 2);
        cancelled.begin_submission();
        assert!(reserve(&sig).is_err());
        cancelled.retire(LandingOutcome::Aborted).unwrap();
        assert_eq!(rings.pending_leases(), 0);

        let uncertain = reserve(&sig).unwrap();
        assert_eq!(uncertain.pending[0].key().epoch, 3);
        uncertain.begin_submission();
        drop(uncertain); // No fence. Neither zero header nor drop permits reuse.
        assert_eq!(rings.pending_leases(), 1);
        assert!(reserve(&sig).is_err());

        let rings = crate::experts::stream_ring::ExpertTransportRings::new(2);
        let sig =
            LiveRingSignal::new(rings.ring(crate::experts::stream_ring::RingKind::FileLanding));
        let first = reserve(&sig).unwrap();
        let second = reserve(&sig).unwrap();
        let first_slot = first.pending[0].key().physical_record;
        assert_ne!(first_slot, second.pending[0].key().physical_record);
        first.begin_submission();
        second.begin_submission();
        assert!(reserve(&sig).is_err());
        first.retire(LandingOutcome::Completed).unwrap();
        let replacement = reserve(&sig).unwrap();
        assert_eq!(replacement.pending[0].key().physical_record, first_slot);
        assert_eq!(replacement.pending[0].key().epoch, 2);
        assert!(reserve(&sig).is_err());
        second.retire(LandingOutcome::Completed).unwrap();
        let next = reserve(&sig).unwrap();
        assert_ne!(next.pending[0].key().physical_record, first_slot);
        assert_eq!(next.pending[0].key().epoch, 2);
        drop((replacement, next));
        assert_eq!(rings.pending_leases(), 0);
    }

    #[test]
    fn routed_land_and_routed_copy_accept_quantized_u_without_dense_only_violation() {
        let device = open_cpu_device();
        let q4_k = Element::named("gguf_q4_k").expect("gguf_q4_k element");
        let q6_k = Element::named("gguf_q6_k").expect("gguf_q6_k element");
        let q8_0 = Element::named("gguf_q8_0").expect("gguf_q8_0 element");
        let q4k_mma16 = Element::named("q4k@mma16").expect("q4k@mma16 element");
        let q6k_mma16 = Element::named("q6k@mma16").expect("q6k@mma16 element");

        // Identity repacks (sg == su == sd == ug == uu == ud) including PackedRows (`q4k@mma16`, rows_per_unit=16)
        // AND external->PackedRows conversion (`gguf_q4_k -> q4k@mma16`).
        for (src_q, dst_q) in [
            (q4_k, q4_k),
            (q8_0, q8_0),
            (q4k_mma16, q4k_mma16),
            (q4_k, q4k_mma16),
        ] {
            let _land = device
                .prepare_kernel_with_regime::<entries::routed_land::Entry>(
                    &entries::routed_land::Spec {
                        sg: src_q,
                        su: src_q,
                        sd: src_q,
                        ug: dst_q,
                        uu: dst_q,
                        ud: dst_q,
                        has_file_ticket: true,
                        has_gate_dst: true,
                        precision: PrecisionContract::default(),
                    },
                    RowRegime::Decode,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "routed_land (has_file_ticket: true) must accept {src_q:?} -> {dst_q:?}: {e:?}"
                    )
                });
        }
        // Mixed-quant MoE (e.g. Qwen3.6-35B-A3B-UD-Q4_K_XL: gate/up = q4k@mma16, down = q6k@mma16).
        for (sg, su, sd, ug, uu, ud) in [
            (q4k_mma16, q4k_mma16, q6k_mma16, q4k_mma16, q4k_mma16, q6k_mma16),
            (q4_k, q4_k, q6_k, q4k_mma16, q4k_mma16, q6k_mma16),
        ] {
            let _land = device
                .prepare_kernel_with_regime::<entries::routed_land::Entry>(
                    &entries::routed_land::Spec {
                        sg,
                        su,
                        sd,
                        ug,
                        uu,
                        ud,
                        has_file_ticket: true,
                        has_gate_dst: true,
                        precision: PrecisionContract::default(),
                    },
                    RowRegime::Decode,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "routed_land (has_file_ticket: true) must accept mixed quant ({sg:?}, {su:?}, {sd:?}) -> ({ug:?}, {uu:?}, {ud:?}): {e:?}"
                    )
                });
        }
        for quant in [q4_k, q8_0, q4k_mma16] {
            let _copy = device
                .prepare_kernel_with_regime::<entries::routed_copy::Entry>(
                    &entries::routed_copy::Spec {
                        u: quant,
                        precision: PrecisionContract::default(),
                    },
                    RowRegime::Decode,
                )
                .unwrap_or_else(|e| {
                    panic!("routed_copy must accept quantized U ({quant:?}): {e:?}")
                });
        }
    }

    #[test]
    fn routed_land_real_file_ticket_e2e_no_miss_and_forced_miss_parity() {
        use std::sync::Arc;

        let device = open_cpu_device();
        let charges = Charges::tally(&device);

        let m = 1u64;
        let h = 16u64;
        let f = 16u64;
        let e = 8u64;
        let k = 2u64;
        let s_bank = 4u64;
        let land_l = m * k;
        let land_v = land_l;

        let to_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let to_i32_bytes = |vals: &[i32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let read_f32 = |t: &Tensor| -> Vec<f32> {
            t.read_to_host()
                .expect("read_to_host")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let read_i32 = |t: &Tensor| -> Vec<i32> {
            t.read_to_host()
                .expect("read_to_host")
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };

        let residual_v: Vec<f32> = (0..(m * h) as usize)
            .map(|i| 0.1 * ((i as f32) - 7.5))
            .collect();
        let norm_v: Vec<f32> = vec![1.0; h as usize];
        // Router strongly selects expert 1 (hit) and expert 6 (miss in step 2).
        let mut router_v = vec![-2.0f32; (e * h) as usize];
        for col in 0..h as usize {
            router_v[1 * (h as usize) + col] = if residual_v[col] >= 0.0 { 1.5 } else { -1.5 };
            router_v[6 * (h as usize) + col] = if residual_v[col] >= 0.0 { 1.2 } else { -1.2 };
        }
        let shared_router_v: Vec<f32> = vec![0.05; h as usize];
        let res_eg: Vec<f32> = (0..(e * f * h) as usize)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.02)
            .collect();
        let res_eu: Vec<f32> = (0..(e * f * h) as usize)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.02)
            .collect();
        let res_ed: Vec<f32> = (0..(e * h * f) as usize)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.02)
            .collect();

        let residual =
            Tensor::from_host(&charges, Element::f32(), &[m, h], &to_bytes(&residual_v))
                .expect("residual");
        let norm =
            Tensor::from_host(&charges, Element::f32(), &[h], &to_bytes(&norm_v)).expect("norm");
        let router =
            Tensor::from_host(&charges, Element::f32(), &[e, h], &to_bytes(&router_v))
                .expect("router");
        let shared_router =
            Tensor::from_host(&charges, Element::f32(), &[h], &to_bytes(&shared_router_v))
                .expect("shared_router");
        let res_eg_t =
            Tensor::from_host(&charges, Element::f32(), &[e, f, h], &to_bytes(&res_eg))
                .expect("res_eg");
        let res_eu_t =
            Tensor::from_host(&charges, Element::f32(), &[e, f, h], &to_bytes(&res_eu))
                .expect("res_eu");
        let res_ed_t =
            Tensor::from_host(&charges, Element::f32(), &[e, h, f], &to_bytes(&res_ed))
                .expect("res_ed");

        // Compute resident reference output via `routed_route` -> `routed_gate_up` -> `routed_down_project`.
        let route_res_k = device
            .prepare_kernel_with_regime::<entries::routed_route::Entry>(
                &entries::routed_route::Spec {
                    k: u32::try_from(k).unwrap(),
                    normalize: true,
                    a: Element::f32(),
                    nw: Element::f32(),
                    rw: Element::f32(),
                    srw: Element::f32(),
                    has_norm: true,
                    has_expert_scale: false,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_route");
        let gu_res_k = device
            .prepare_kernel_with_regime::<entries::routed_gate_up::Entry>(
                &entries::routed_gate_up::Spec {
                    act: entries::routed_gate_up::GluActivation::Silu,
                    glu_limit: None,
                    gate_cap: None,
                    up_cap: None,
                    a: Element::f32(),
                    egw: Element::f32(),
                    euw: Element::f32(),
                    has_tier_gate: false,
                    has_tier_up: false,
                    has_gate_scale: false,
                    has_up_scale: false,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_gate_up");
        let down_k = device
            .prepare_kernel_with_regime::<entries::routed_down_project::Entry>(
                &entries::routed_down_project::Spec {
                    pass: entries::routed_down_project::DecodePass::BackAll,
                    a: Element::f32(),
                    edw: Element::f32(),
                    has_tier_down: false,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_down_project");

        let ref_norm = Tensor::zeros(&charges, Element::f32(), &[m, h]).expect("ref_norm");
        let ref_routes = Tensor::zeros(&charges, Element::u32(), &[m, k]).expect("ref_routes");
        let ref_scores = Tensor::zeros(&charges, Element::f32(), &[m, k]).expect("ref_scores");
        let ref_coeff = Tensor::zeros(&charges, Element::f32(), &[m]).expect("ref_coeff");
        let ref_prod = Tensor::zeros(&charges, Element::f32(), &[m, k, f]).expect("ref_prod");
        let ref_down = Tensor::zeros(&charges, Element::f32(), &[m, k, h]).expect("ref_down");

        {
            let mut enc = DispatchEncoder::with_capacity(12, 0);
            enc.push_tensor("residual", &residual, false);
            enc.push_opt_tensor("norm", Some(&norm), false);
            enc.push_tensor("router", &router, false);
            enc.push_tensor("shared_router", &shared_router, false);
            enc.push_opt_tensor("expert_scale", None, false);
            enc.push_scalar_f32("eps", 1e-6);
            enc.push_tensor("normalized", &ref_norm, true);
            enc.push_tensor("routes", &ref_routes, true);
            enc.push_tensor("scores", &ref_scores, true);
            enc.push_tensor("coefficient", &ref_coeff, true);
            seismic::step::enqueue(&device, &route_res_k.bind_encoded(&enc).unwrap(), enc)
            .expect("run ref route")
            .wait()
            .expect("wait ref route");

            // Identity sources for resident reference (expert idx == bank slot).
            let ref_route_vals: Vec<i32> = read_i32(&ref_routes);
            let ref_sources = Tensor::from_host(
                &charges,
                Element::i32(),
                &[m, k],
                &to_i32_bytes(&ref_route_vals),
            )
            .expect("ref_sources");

            let mut gu_enc = DispatchEncoder::with_capacity(12, 0);
            gu_enc.push_dim("E", e);
            gu_enc.push_dim("TR", 0);
            gu_enc.push_tensor("normalized", &ref_norm, false);
            gu_enc.push_tensor("routes", &ref_routes, false);
            gu_enc.push_tensor("sources", &ref_sources, false);
            gu_enc.push_tensor("expert_gate", &res_eg_t, false);
            gu_enc.push_tensor("expert_up", &res_eu_t, false);
            gu_enc.push_opt_tensor("tier_gate", None, false);
            gu_enc.push_opt_tensor("tier_up", None, false);
            gu_enc.push_opt_tensor("gate_scale", None, false);
            gu_enc.push_opt_tensor("up_scale", None, false);
            gu_enc.push_tensor("product", &ref_prod, true);
            seismic::step::enqueue(&device, &gu_res_k.bind_encoded(&gu_enc).unwrap(), gu_enc)
            .expect("run ref gate_up")
            .wait()
            .expect("wait ref gate_up");

            let mut dn_enc = DispatchEncoder::with_capacity(8, 0);
            dn_enc.push_dim("TR", 0);
            dn_enc.push_tensor("product", &ref_prod, false);
            dn_enc.push_tensor("initial_sources", &ref_sources, false);
            dn_enc.push_tensor("sources", &ref_sources, false);
            dn_enc.push_tensor("expert_down", &res_ed_t, false);
            dn_enc.push_opt_tensor("tier_down", None, false);
            dn_enc.push_tensor("published", &ref_down, true);
            seismic::step::enqueue(&device, &down_k.bind_encoded(&dn_enc).unwrap(), dn_enc)
            .expect("run ref down")
            .wait()
            .expect("wait ref down");
        }
        let ref_down_vals = read_f32(&ref_down);

        // Prepare REAL streamed kernels (`routed_route_streamed` + `routed_land` with `has_file_ticket: true`).
        let route_streamed_k = device
            .prepare_kernel_with_regime::<entries::routed_route_streamed::Entry>(
                &entries::routed_route_streamed::Spec {
                    k: u32::try_from(k).unwrap(),
                    has_forced_routes: false,
                    normalize: true,
                    has_expert_scale: false,
                    a: Element::f32(),
                    nw: Element::f32(),
                    rw: Element::f32(),
                    srw: Element::f32(),
                    sg: Element::f32(),
                    su: Element::f32(),
                    sd: Element::f32(),
                    has_norm: true,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_route_streamed");
        let land_k = device
            .prepare_kernel_with_regime::<entries::routed_land::Entry>(
                &entries::routed_land::Spec {
                    sg: Element::f32(),
                    su: Element::f32(),
                    sd: Element::f32(),
                    ug: Element::f32(),
                    uu: Element::f32(),
                    ud: Element::f32(),
                    has_file_ticket: true,
                    has_gate_dst: true,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_land (has_file_ticket: true)");

        // Set up ExpertTransport + FileLanding ring + payload planes REGISTERED BEFORE ANY LAUNCH OR RETIRE!
        let transport = crate::experts::transport::ExpertTransport::new_registry_only();
        let file_ring = transport
            .stream_rings()
            .ring(crate::experts::stream_ring::RingKind::FileLanding);

        let staging_gate =
            Tensor::zeros(&charges, Element::f32(), &[land_v, f, h]).expect("staging_gate");
        let staging_up =
            Tensor::zeros(&charges, Element::f32(), &[land_v, f, h]).expect("staging_up");
        let staging_down =
            Tensor::zeros(&charges, Element::f32(), &[land_v, h, f]).expect("staging_down");
        let landing_meta = Tensor::from_host(
            &charges,
            Element::i32(),
            &[land_l, 2],
            &to_i32_bytes(&vec![-1i32; (land_l as usize) * 2]),
        )
        .expect("landing_meta");
        let landed_slots = Tensor::from_host(
            &charges,
            Element::i32(),
            &[m, k],
            &to_i32_bytes(&vec![-1i32; (m * k) as usize]),
        )
        .expect("landed_slots");

        let planes = crate::experts::transport::FileLandingPlanes {
            staging_gate: Some(staging_gate.clone()),
            staging_up: staging_up.clone(),
            staging_down: staging_down.clone(),
            landing_meta: landing_meta.clone(),
            landed_slots: landed_slots.clone(),
        };

        let s_norm = Tensor::zeros(&charges, Element::f32(), &[m, h]).expect("s_norm");
        let s_routes = Tensor::zeros(&charges, Element::u32(), &[m, k]).expect("s_routes");
        let s_scores = Tensor::zeros(&charges, Element::f32(), &[m, k]).expect("s_scores");
        let s_coeff = Tensor::zeros(&charges, Element::f32(), &[m]).expect("s_coeff");
        let s_sources = Tensor::zeros(&charges, Element::i32(), &[m, k]).expect("s_sources");
        let s_prod = Tensor::zeros(&charges, Element::f32(), &[m, k, f]).expect("s_prod");
        let s_down = Tensor::zeros(&charges, Element::f32(), &[m, k, h]).expect("s_down");

        let fh = (f * h) as usize;
        // ---- STEP 1: NO-MISS STEP (both experts 1 & 6 already in bank slots 2 & 3) ----
        {
            let mut bank_eg = vec![-99.0f32; (s_bank * f * h) as usize];
            let mut bank_eu = vec![-99.0f32; (s_bank * f * h) as usize];
            let mut bank_ed = vec![-99.0f32; (s_bank * h * f) as usize];
            bank_eg[2 * fh..3 * fh].copy_from_slice(&res_eg[1 * fh..2 * fh]);
            bank_eu[2 * fh..3 * fh].copy_from_slice(&res_eu[1 * fh..2 * fh]);
            bank_ed[2 * fh..3 * fh].copy_from_slice(&res_ed[1 * fh..2 * fh]);
            bank_eg[3 * fh..4 * fh].copy_from_slice(&res_eg[6 * fh..7 * fh]);
            bank_eu[3 * fh..4 * fh].copy_from_slice(&res_eu[6 * fh..7 * fh]);
            bank_ed[3 * fh..4 * fh].copy_from_slice(&res_ed[6 * fh..7 * fh]);

            let bank_eg_t =
                Tensor::from_host(&charges, Element::f32(), &[s_bank, f, h], &to_bytes(&bank_eg))
                    .expect("bank_eg");
            let bank_eu_t =
                Tensor::from_host(&charges, Element::f32(), &[s_bank, f, h], &to_bytes(&bank_eu))
                    .expect("bank_eu");
            let bank_ed_t =
                Tensor::from_host(&charges, Element::f32(), &[s_bank, h, f], &to_bytes(&bank_ed))
                    .expect("bank_ed");
            let mut place_v = vec![-1i32; e as usize];
            place_v[1] = 2;
            place_v[6] = 3;
            let placement =
                Tensor::from_host(&charges, Element::i32(), &[e], &to_i32_bytes(&place_v))
                    .expect("placement");

            let (lease1, _) = planes
                .reserve_and_bind(&file_ring)
                .expect("reserve+bind no-miss epoch");
            let key1 = lease1.key();

            let mut enc = DispatchEncoder::with_capacity(22, 0);
            enc.push_dim("S", s_bank);
            enc.push_dim("TR", 0);
            enc.push_dim("FLIGHT", u64::from(file_ring.record_count()));
            enc.push_dim("LANES", 1);
            enc.push_dim("L", land_l);
            enc.push_dim("V", land_v);
            enc.push_dim("F", f);
            enc.push_tensor("residual", &residual, false);
            enc.push_opt_tensor("norm", Some(&norm), false);
            enc.push_tensor("router", &router, false);
            enc.push_tensor("shared_router", &shared_router, false);
            enc.push_opt_tensor("expert_scale", None, false);
            enc.push_scalar_u32("e_start", 0);
            enc.push_scalar_u32("e_end", placement.extents()[0] as u32);
            enc.push_opt_tensor("forced_routes", None, false);
            enc.push_tensor("placement", &placement, false);
            enc.push_ring("file_ring", &file_ring);
            enc.push_scalar_u32("slot", key1.physical_record);
            enc.push_scalar_u32("lane", 0);
            enc.push_scalar_u64("epoch", key1.epoch);
            enc.push_scalar_f32("eps", 1e-6);
            enc.push_tensor("normalized", &s_norm, true);
            enc.push_tensor("routes", &s_routes, true);
            enc.push_tensor("scores", &s_scores, true);
            enc.push_tensor("coefficient", &s_coeff, true);
            enc.push_tensor("sources", &s_sources, true);
            seismic::step::enqueue(&device, &route_streamed_k.bind_encoded(&enc).unwrap(), enc)
            .expect("run no-miss route_streamed")
            .wait()
            .expect("wait no-miss route_streamed");

            // No-miss step must leave header Free (0) and `routed_land` must exit immediately without hanging!
            let hdr1 = file_ring
                .instance()
                .load_header(key1.physical_record)
                .expect("load_header no-miss");
            assert_eq!(hdr1.epoch(), 0, "no-miss step must not signal FileLanding");

            let mut land_enc = DispatchEncoder::with_capacity(8, 0);
            land_enc.push_dim("L", land_l);
            land_enc.push_dim("V", land_v);
            land_enc.push_dim("TR", 0);
            land_enc.push_lease("file_ticket", &lease1);
            land_enc.push_opt_tensor("gate_dst", Some(&bank_eg_t), true);
            land_enc.push_tensor("up_dst", &bank_eu_t, true);
            land_enc.push_tensor("down_dst", &bank_ed_t, true);
            land_enc.push_tensor("sources", &s_sources, true);
            seismic::step::enqueue(&device, &land_k.bind_encoded(&land_enc).unwrap(), land_enc)
            .expect("run no-miss routed_land")
            .wait()
            .expect("wait no-miss routed_land");

            let mut gu_enc = DispatchEncoder::with_capacity(12, 0);
            gu_enc.push_dim("E", e);
            gu_enc.push_dim("TR", 0);
            gu_enc.push_tensor("normalized", &s_norm, false);
            gu_enc.push_tensor("routes", &s_routes, false);
            gu_enc.push_tensor("sources", &s_sources, false);
            gu_enc.push_tensor("expert_gate", &bank_eg_t, false);
            gu_enc.push_tensor("expert_up", &bank_eu_t, false);
            gu_enc.push_opt_tensor("tier_gate", None, false);
            gu_enc.push_opt_tensor("tier_up", None, false);
            gu_enc.push_opt_tensor("gate_scale", None, false);
            gu_enc.push_opt_tensor("up_scale", None, false);
            gu_enc.push_tensor("product", &s_prod, true);
            seismic::step::enqueue(&device, &gu_res_k.bind_encoded(&gu_enc).unwrap(), gu_enc)
            .expect("run no-miss gate_up")
            .wait()
            .expect("wait no-miss gate_up");

            let mut dn_enc = DispatchEncoder::with_capacity(8, 0);
            dn_enc.push_dim("TR", 0);
            dn_enc.push_tensor("product", &s_prod, false);
            dn_enc.push_tensor("initial_sources", &s_sources, false);
            dn_enc.push_tensor("sources", &s_sources, false);
            dn_enc.push_tensor("expert_down", &bank_ed_t, false);
            dn_enc.push_opt_tensor("tier_down", None, false);
            dn_enc.push_tensor("published", &s_down, true);
            seismic::step::enqueue(&device, &down_k.bind_encoded(&dn_enc).unwrap(), dn_enc)
            .expect("run no-miss down")
            .wait()
            .expect("wait no-miss down");

            let got = read_f32(&s_down);
            let max_abs = got
                .iter()
                .zip(ref_down_vals.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= 1e-5,
                "no-miss step parity failed: max_abs={max_abs}"
            );
            assert_eq!(
                file_ring.instance().complete_device_signal(lease1),
                1
            );
        }

        // ---- STEP 2: FORCED FILE-ONLY MISS STEP (expert 1 hit at slot 2, expert 6 Absent -> landed by REAL GPU `routed_land`!) ----
        {
            let mut bank_eg = vec![-99.0f32; (s_bank * f * h) as usize];
            let mut bank_eu = vec![-99.0f32; (s_bank * f * h) as usize];
            let mut bank_ed = vec![-99.0f32; (s_bank * h * f) as usize];
            // ONLY expert 1 is pre-populated in bank slot 2; slot 3 is poison (-99.0) until `routed_land` copies it!
            bank_eg[2 * fh..3 * fh].copy_from_slice(&res_eg[1 * fh..2 * fh]);
            bank_eu[2 * fh..3 * fh].copy_from_slice(&res_eu[1 * fh..2 * fh]);
            bank_ed[2 * fh..3 * fh].copy_from_slice(&res_ed[1 * fh..2 * fh]);

            let bank_eg_t =
                Tensor::from_host(&charges, Element::f32(), &[s_bank, f, h], &to_bytes(&bank_eg))
                    .expect("bank_eg");
            let bank_eu_t =
                Tensor::from_host(&charges, Element::f32(), &[s_bank, f, h], &to_bytes(&bank_eu))
                    .expect("bank_eu");
            let bank_ed_t =
                Tensor::from_host(&charges, Element::f32(), &[s_bank, h, f], &to_bytes(&bank_ed))
                    .expect("bank_ed");
            let mut place_v = vec![-1i32; e as usize];
            place_v[1] = 2;
            let placement =
                Tensor::from_host(&charges, Element::i32(), &[e], &to_i32_bytes(&place_v))
                    .expect("placement");

            let (lease2, _) = planes
                .reserve_and_bind(&file_ring)
                .expect("reserve+bind forced-miss epoch");
            let key2 = lease2.key();

            let mut enc = DispatchEncoder::with_capacity(22, 0);
            enc.push_dim("S", s_bank);
            enc.push_dim("TR", 0);
            enc.push_dim("FLIGHT", u64::from(file_ring.record_count()));
            enc.push_dim("LANES", 1);
            enc.push_dim("L", land_l);
            enc.push_dim("V", land_v);
            enc.push_dim("F", f);
            enc.push_tensor("residual", &residual, false);
            enc.push_opt_tensor("norm", Some(&norm), false);
            enc.push_tensor("router", &router, false);
            enc.push_tensor("shared_router", &shared_router, false);
            enc.push_opt_tensor("expert_scale", None, false);
            enc.push_scalar_u32("e_start", 0);
            enc.push_scalar_u32("e_end", placement.extents()[0] as u32);
            enc.push_opt_tensor("forced_routes", None, false);
            enc.push_tensor("placement", &placement, false);
            enc.push_ring("file_ring", &file_ring);
            enc.push_scalar_u32("slot", key2.physical_record);
            enc.push_scalar_u32("lane", 0);
            enc.push_scalar_u64("epoch", key2.epoch);
            enc.push_scalar_f32("eps", 1e-6);
            enc.push_tensor("normalized", &s_norm, true);
            enc.push_tensor("routes", &s_routes, true);
            enc.push_tensor("scores", &s_scores, true);
            enc.push_tensor("coefficient", &s_coeff, true);
            enc.push_tensor("sources", &s_sources, true);
            seismic::step::enqueue(&device, &route_streamed_k.bind_encoded(&enc).unwrap(), enc)
            .expect("run forced-miss route_streamed")
            .wait()
            .expect("wait forced-miss route_streamed");

            // Verify `sources` has real `-1` (Absent) BEFORE `routed_land` runs — ZERO manual patching!
            let pre_sources = read_i32(&s_sources);
            assert!(
                pre_sources.contains(&-1) && pre_sources.contains(&2),
                "expected Bank(2) hit and Absent(-1) file-only miss before routed_land, got {pre_sources:?}"
            );

            // Spawn host file-service thread: polls `FileLanding` for `InFlight`, stages missed expert 6
            // into the registered `FileBundle` payload planes, and publishes `Ready(complete=true)` BEFORE
            // GPU completion can depend on it!
            let mut stg_g = staging_gate.clone();
            let mut stg_u = staging_up.clone();
            let mut stg_d = staging_down.clone();
            let mut meta_t = landing_meta.clone();
            let mut slots_t = landed_slots.clone();
            let routes_snap = read_i32(&s_routes);
            let sources_snap = pre_sources.clone();
            let res_eg_c = res_eg.clone();
            let res_eu_c = res_eu.clone();
            let res_ed_c = res_ed.clone();

            let job = crate::experts::transport::SignalJob {
                ring: file_ring.clone(),
                key: key2,
                work: SignalWork::File {
                    ordered_stage: None,
                    produce: Box::new(move |_| {
                        let mut stg_g_buf = vec![0.0f32; (land_v as usize) * fh];
                        let mut stg_u_buf = vec![0.0f32; (land_v as usize) * fh];
                        let mut stg_d_buf = vec![0.0f32; (land_v as usize) * fh];
                        let mut meta_buf = vec![-1i32; (land_l as usize) * 2];
                        let mut slots_buf = vec![-1i32; (m * k) as usize];
                        let mut staged = 0usize;
                        let dst_slot = 3usize;
                        for idx in 0..sources_snap.len() {
                            if sources_snap[idx] == -1 {
                                let exp = routes_snap[idx] as usize;
                                stg_g_buf[staged * fh..(staged + 1) * fh]
                                    .copy_from_slice(&res_eg_c[exp * fh..(exp + 1) * fh]);
                                stg_u_buf[staged * fh..(staged + 1) * fh]
                                    .copy_from_slice(&res_eu_c[exp * fh..(exp + 1) * fh]);
                                stg_d_buf[staged * fh..(staged + 1) * fh]
                                    .copy_from_slice(&res_ed_c[exp * fh..(exp + 1) * fh]);
                                meta_buf[staged * 2] = staged as i32;
                                meta_buf[staged * 2 + 1] = dst_slot as i32;
                                slots_buf[idx] = dst_slot as i32;
                                staged += 1;
                            }
                        }
                        let b_g: Vec<u8> = stg_g_buf.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let b_u: Vec<u8> = stg_u_buf.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let b_d: Vec<u8> = stg_d_buf.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let b_m: Vec<u8> = meta_buf.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let b_s: Vec<u8> = slots_buf.iter().flat_map(|v| v.to_le_bytes()).collect();
                        stg_g.write_from_host(&b_g).map_err(|e| format!("write stg_g: {e}"))?;
                        stg_u.write_from_host(&b_u).map_err(|e| format!("write stg_u: {e}"))?;
                        stg_d.write_from_host(&b_d).map_err(|e| format!("write stg_d: {e}"))?;
                        meta_t.write_from_host(&b_m).map_err(|e| format!("write meta: {e}"))?;
                        slots_t.write_from_host(&b_s).map_err(|e| format!("write slots: {e}"))?;
                        Ok((staged as u16, None))
                    }),
                },
            };
            let host_service = crate::experts::transport::ExpertTransport::serve_signals(vec![job], 1);

            // Launch REAL `routed_land` (`has_file_ticket: true`) — waits on ring, copies staged expert 6
            // into bank slot 3, updates `sources` from `-1` -> `3` on device, and retires!
            let mut land_enc = DispatchEncoder::with_capacity(8, 0);
            land_enc.push_dim("L", land_l);
            land_enc.push_dim("V", land_v);
            land_enc.push_dim("TR", 0);
            land_enc.push_lease("file_ticket", &lease2);
            land_enc.push_opt_tensor("gate_dst", Some(&bank_eg_t), true);
            land_enc.push_tensor("up_dst", &bank_eu_t, true);
            land_enc.push_tensor("down_dst", &bank_ed_t, true);
            land_enc.push_tensor("sources", &s_sources, true);
            seismic::step::enqueue(&device, &land_k.bind_encoded(&land_enc).unwrap(), land_enc)
            .expect("run forced-miss routed_land")
            .wait()
            .expect("wait forced-miss routed_land");

            let serviced = host_service.retire(LandingOutcome::Completed)
                .expect("host file-service succeeded");
            assert_eq!(serviced, 1, "host file-service must observe InFlight and publish Ready");

            // Verify `routed_land` updated `sources` on device from `-1` -> `3`!
            let post_sources = read_i32(&s_sources);
            assert!(
                post_sources.contains(&2) && post_sources.contains(&3) && !post_sources.contains(&-1),
                "routed_land must update Absent(-1) -> Bank(3) on device, got {post_sources:?}"
            );

            // Run downstream `routed_gate_up` -> `routed_down_project` reading the landed bank slot 3!
            let mut gu_enc = DispatchEncoder::with_capacity(12, 0);
            gu_enc.push_dim("E", e);
            gu_enc.push_dim("TR", 0);
            gu_enc.push_tensor("normalized", &s_norm, false);
            gu_enc.push_tensor("routes", &s_routes, false);
            gu_enc.push_tensor("sources", &s_sources, false);
            gu_enc.push_tensor("expert_gate", &bank_eg_t, false);
            gu_enc.push_tensor("expert_up", &bank_eu_t, false);
            gu_enc.push_opt_tensor("tier_gate", None, false);
            gu_enc.push_opt_tensor("tier_up", None, false);
            gu_enc.push_opt_tensor("gate_scale", None, false);
            gu_enc.push_opt_tensor("up_scale", None, false);
            gu_enc.push_tensor("product", &s_prod, true);
            seismic::step::enqueue(&device, &gu_res_k.bind_encoded(&gu_enc).unwrap(), gu_enc)
            .expect("run forced-miss gate_up")
            .wait()
            .expect("wait forced-miss gate_up");

            let mut dn_enc = DispatchEncoder::with_capacity(8, 0);
            dn_enc.push_dim("TR", 0);
            dn_enc.push_tensor("product", &s_prod, false);
            dn_enc.push_tensor("initial_sources", &s_sources, false);
            dn_enc.push_tensor("sources", &s_sources, false);
            dn_enc.push_tensor("expert_down", &bank_ed_t, false);
            dn_enc.push_opt_tensor("tier_down", None, false);
            dn_enc.push_tensor("published", &s_down, true);
            seismic::step::enqueue(&device, &down_k.bind_encoded(&dn_enc).unwrap(), dn_enc)
            .expect("run forced-miss down")
            .wait()
            .expect("wait forced-miss down");

            let got = read_f32(&s_down);
            let max_abs = got
                .iter()
                .zip(ref_down_vals.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= 1e-5,
                "forced-miss step parity failed: max_abs={max_abs}"
            );
            assert_eq!(
                file_ring.instance().complete_device_signal(lease2),
                1
            );
        }
    }

    #[test]
    fn routed_land_overlapping_multi_layer_misses_ab_and_fault_unblock() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let device = open_cpu_device();
        let charges = Charges::tally(&device);

        let m = 1u64;
        let h = 16u64;
        let f = 16u64;
        let k = 2u64;
        let s_bank = 4u64;
        let land_l = m * k;
        let land_v = land_l;
        let fh = (f * h) as usize;

        let to_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let to_i32_bytes = |vals: &[i32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let read_f32 = |t: &Tensor| -> Vec<f32> {
            t.read_to_host()
                .expect("read_to_host")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let read_i32 = |t: &Tensor| -> Vec<i32> {
            t.read_to_host()
                .expect("read_to_host")
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };

        let land_k = device
            .prepare_kernel_with_regime::<entries::routed_land::Entry>(
                &entries::routed_land::Spec {
                    sg: Element::f32(),
                    su: Element::f32(),
                    sd: Element::f32(),
                    ug: Element::f32(),
                    uu: Element::f32(),
                    ud: Element::f32(),
                    has_file_ticket: true,
                    has_gate_dst: true,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_land");
        let route_streamed_k = device
            .prepare_kernel_with_regime::<entries::routed_route_streamed::Entry>(
                &entries::routed_route_streamed::Spec {
                    k: u32::try_from(k).unwrap(),
                    has_forced_routes: false,
                    normalize: true,
                    has_expert_scale: false,
                    a: Element::f32(),
                    nw: Element::f32(),
                    rw: Element::f32(),
                    srw: Element::f32(),
                    sg: Element::f32(),
                    su: Element::f32(),
                    sd: Element::f32(),
                    has_norm: true,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_route_streamed");

        let e_cnt = 8u64;
        let residual = Tensor::from_host(
            &charges,
            Element::f32(),
            &[m, h],
            &to_bytes(&(0..(m * h) as usize).map(|i| 0.1 * ((i as f32) - 7.5)).collect::<Vec<_>>()),
        )
        .unwrap();
        let norm = Tensor::from_host(&charges, Element::f32(), &[h], &to_bytes(&vec![1.0f32; h as usize])).unwrap();
        let router = Tensor::from_host(&charges, Element::f32(), &[e_cnt, h], &to_bytes(&vec![0.1f32; (e_cnt * h) as usize])).unwrap();
        let shared_router = Tensor::from_host(&charges, Element::f32(), &[h], &to_bytes(&vec![0.05f32; h as usize])).unwrap();
        // All experts Absent (-1) so `routed_route_streamed` unconditionally signals `InFlight` on GPU!
        let miss_placement = Tensor::from_host(&charges, Element::i32(), &[e_cnt], &to_i32_bytes(&vec![-1i32; e_cnt as usize])).unwrap();
        let s_norm = Tensor::zeros(&charges, Element::f32(), &[m, h]).unwrap();
        let s_routes = Tensor::zeros(&charges, Element::u32(), &[m, k]).unwrap();
        let s_scores = Tensor::zeros(&charges, Element::f32(), &[m, k]).unwrap();
        let s_coeff = Tensor::zeros(&charges, Element::f32(), &[m]).unwrap();
        let s_sources = Tensor::zeros(&charges, Element::i32(), &[m, k]).unwrap();

        let signal_gpu_miss = |ring: &seismic::kernel::RingHandle, key: seismic::kernel::ChannelRecordKey| {
            let mut enc = DispatchEncoder::with_capacity(22, 0);
            enc.push_dim("S", s_bank);
            enc.push_dim("TR", 0);
            enc.push_dim("FLIGHT", u64::from(ring.record_count()));
            enc.push_dim("LANES", 1);
            enc.push_dim("L", land_l);
            enc.push_dim("V", land_v);
            enc.push_dim("F", f);
            enc.push_tensor("residual", &residual, false);
            enc.push_opt_tensor("norm", Some(&norm), false);
            enc.push_tensor("router", &router, false);
            enc.push_tensor("shared_router", &shared_router, false);
            enc.push_opt_tensor("expert_scale", None, false);
            enc.push_scalar_u32("e_start", 0);
            enc.push_scalar_u32("e_end", miss_placement.extents()[0] as u32);
            enc.push_opt_tensor("forced_routes", None, false);
            enc.push_tensor("placement", &miss_placement, false);
            enc.push_ring("file_ring", ring);
            enc.push_scalar_u32("slot", key.physical_record);
            enc.push_scalar_u32("lane", 0);
            enc.push_scalar_u64("epoch", key.epoch);
            enc.push_scalar_f32("eps", 1e-6);
            enc.push_tensor("normalized", &s_norm, true);
            enc.push_tensor("routes", &s_routes, true);
            enc.push_tensor("scores", &s_scores, true);
            enc.push_tensor("coefficient", &s_coeff, true);
            enc.push_tensor("sources", &s_sources, true);
            seismic::step::enqueue(&device, &route_streamed_k.bind_encoded(&enc).unwrap(), enc)
            .expect("signal gpu miss")
            .wait()
            .expect("wait gpu miss");
        };

        let make_planes = |fill_val: f32, dst_slot: i32| {
            let stg_g = Tensor::from_host(
                &charges,
                Element::f32(),
                &[land_v, f, h],
                &to_bytes(&vec![fill_val; (land_v as usize) * fh]),
            )
            .expect("stg_g");
            let stg_u = Tensor::from_host(
                &charges,
                Element::f32(),
                &[land_v, f, h],
                &to_bytes(&vec![fill_val + 1.0; (land_v as usize) * fh]),
            )
            .expect("stg_u");
            let stg_d = Tensor::from_host(
                &charges,
                Element::f32(),
                &[land_v, h, f],
                &to_bytes(&vec![fill_val + 2.0; (land_v as usize) * fh]),
            )
            .expect("stg_d");
            let meta = Tensor::from_host(
                &charges,
                Element::i32(),
                &[land_l, 2],
                &to_i32_bytes(&[0, dst_slot, -1, -1]),
            )
            .expect("meta");
            let slots = Tensor::from_host(
                &charges,
                Element::i32(),
                &[m, k],
                &to_i32_bytes(&[2, dst_slot]),
            )
            .expect("slots");
            crate::experts::transport::FileLandingPlanes {
                staging_gate: Some(stg_g),
                staging_up: stg_u,
                staging_down: stg_d,
                landing_meta: meta,
                landed_slots: slots,
            }
        };

        let transport = crate::experts::transport::ExpertTransport::new_registry_only();
        let file_ring = transport
            .stream_rings()
            .ring(crate::experts::stream_ring::RingKind::FileLanding);

        // (1) TWO overlapping layers sharing ONE `FileLanding` ring with DIFFERENT payload values
        //     and DIFFERENT destination slots (layer 0 -> slot 1 with 11.0, layer 1 -> slot 3 with 22.0).
        let planes_l0 = make_planes(11.0, 1);
        let planes_l1 = make_planes(22.0, 3);
        let (lease_l0, owner_l0) = planes_l0
            .reserve_and_bind(&file_ring)
            .expect("reserve layer 0");
        let (lease_l1, owner_l1) = planes_l1
            .reserve_and_bind(&file_ring)
            .expect("reserve layer 1");
        let key_l0 = lease_l0.key();
        let key_l1 = lease_l1.key();
        assert_ne!(
            key_l0.physical_record, key_l1.physical_record,
            "overlapping layers must occupy disjoint ring records"
        );
        assert!(owner_l0.has_payload() && owner_l1.has_payload());

        // Simulate both layers signalling `InFlight` (including a delayed signal on layer 1 arriving
        // past host poll intervals) while `serve_signals` services BOTH concurrently.
        let service = crate::experts::transport::ExpertTransport::serve_signals(vec![
            crate::experts::transport::SignalJob {
                ring: file_ring.clone(),
                key: key_l0,
                work: SignalWork::File { ordered_stage: None, produce: Box::new(|_| Ok((1, None))) },
            },
            crate::experts::transport::SignalJob {
                ring: file_ring.clone(),
                key: key_l1,
                work: SignalWork::File { ordered_stage: None, produce: Box::new(|_| Ok((1, None))) },
            },
        ], 0);

        // Layer 0 signals immediately on GPU; Layer 1 signals after a 25ms delay (proving service stays alive!).
        signal_gpu_miss(&file_ring, key_l0);
        std::thread::sleep(std::time::Duration::from_millis(25));
        signal_gpu_miss(&file_ring, key_l1);

        // Run `routed_land` for BOTH overlapping layers and verify ZERO cross-layer overwrite!
        for (lease, expected_val, expected_slot) in
            [(&lease_l0, 11.0f32, 1usize), (&lease_l1, 22.0f32, 3usize)]
        {
            let eg = Tensor::zeros(&charges, Element::f32(), &[s_bank, f, h]).unwrap();
            let eu = Tensor::zeros(&charges, Element::f32(), &[s_bank, f, h]).unwrap();
            let ed = Tensor::zeros(&charges, Element::f32(), &[s_bank, h, f]).unwrap();
            let src = Tensor::from_host(
                &charges,
                Element::i32(),
                &[m, k],
                &to_i32_bytes(&[2, -1]),
            )
            .unwrap();
            let mut land_enc = DispatchEncoder::with_capacity(8, 0);
            land_enc.push_dim("L", land_l);
            land_enc.push_dim("V", land_v);
            land_enc.push_dim("TR", 0);
            land_enc.push_lease("file_ticket", lease);
            land_enc.push_opt_tensor("gate_dst", Some(&eg), true);
            land_enc.push_tensor("up_dst", &eu, true);
            land_enc.push_tensor("down_dst", &ed, true);
            land_enc.push_tensor("sources", &src, true);
            seismic::step::enqueue(&device, &land_k.bind_encoded(&land_enc).unwrap(), land_enc)
            .expect("run overlapping routed_land")
            .wait()
            .expect("wait overlapping routed_land");

            let eg_v = read_f32(&eg);
            assert!(
                (eg_v[expected_slot * fh] - expected_val).abs() < 1e-5,
                "layer slot {expected_slot} must contain {expected_val}, got {}",
                eg_v[expected_slot * fh]
            );
            assert_eq!(read_i32(&src), vec![2, expected_slot as i32]);
        }
        assert_eq!(service.retire(LandingOutcome::Completed).expect("service finish"), 2);

        // Reclamation releases each payload even while an observer lives.
        assert_eq!(
            file_ring.instance().complete_device_signal(lease_l0),
            1
        );
        assert_eq!(
            file_ring.instance().complete_device_signal(lease_l1),
            1
        );
        assert!(!owner_l0.has_payload() && !owner_l1.has_payload());

        // (2) Staged read error MUST mark `Faulted`, unblock GPU `routed_land`, and propagate `Err`
        //     so NO next decode publication can proceed!
        let (lease_err, owner_err) = planes_l0
            .reserve_and_bind(&file_ring)
            .expect("reserve fault test");
        let key_err = lease_err.key();
        let fault_service = crate::experts::transport::ExpertTransport::serve_signals(vec![
            crate::experts::transport::SignalJob {
                ring: file_ring.clone(),
                key: key_err,
                work: SignalWork::File { ordered_stage: None, produce: Box::new(|_| Err("simulated NVMe read I/O error".to_owned())) },
            },
        ], 0);
        signal_gpu_miss(&file_ring, key_err);

        let eg = Tensor::zeros(&charges, Element::f32(), &[s_bank, f, h]).unwrap();
        let eu = Tensor::zeros(&charges, Element::f32(), &[s_bank, f, h]).unwrap();
        let ed = Tensor::zeros(&charges, Element::f32(), &[s_bank, h, f]).unwrap();
        let src = Tensor::from_host(
            &charges,
            Element::i32(),
            &[m, k],
            &to_i32_bytes(&[2, -1]),
        )
        .unwrap();
        let mut land_enc = DispatchEncoder::with_capacity(8, 0);
        land_enc.push_dim("L", land_l);
        land_enc.push_dim("V", land_v);
        land_enc.push_dim("TR", 0);
        land_enc.push_lease("file_ticket", &lease_err);
        land_enc.push_opt_tensor("gate_dst", Some(&eg), true);
        land_enc.push_tensor("up_dst", &eu, true);
        land_enc.push_tensor("down_dst", &ed, true);
        land_enc.push_tensor("sources", &src, true);
        seismic::step::enqueue(&device, &land_k.bind_encoded(&land_enc).unwrap(), land_enc)
        .expect("faulted routed_land must unblock cleanly")
        .wait()
        .expect("wait faulted routed_land");

        // Sources must remain unmodified (`[2, -1]`) and `fault_service.retire(LandingOutcome::Completed)` must return `Err`!
        assert_eq!(read_i32(&src), vec![2, -1]);
        let err = fault_service
            .retire(LandingOutcome::Completed)
            .expect_err("staging fault must propagate Err before any next decode publication");
        assert!(err.contains("simulated NVMe read I/O error"), "got: {err}");
        assert_eq!(
            file_ring.instance().complete_device_signal(lease_err),
            1
        );
        assert!(!owner_err.has_payload());
    }

    #[test]
    fn routed_land_reordered_mma16_matches_resident_import() {
        use std::io::Write;

        let device = open_cpu_device();
        let charges = Charges::tally(&device);
        let q4_k = Element::named("gguf_q4_k").expect("gguf_q4_k element");
        let q4k_mma16 = Element::named("q4k@mma16").expect("q4k@mma16 element");

        // 1 Q4_K superblock = 256 elements = 144 bytes; rows_per_unit = 16 for q4k@mma16.
        let m = 1u64;
        let k = 1u64;
        let f = 256u64;
        let h = 256u64;
        let s_bank = 2u64;
        let target_slot = 1usize;
        let superblock_bytes = 144usize;
        let expert_bytes = (f as usize) * superblock_bytes;

        let make_q4k_bytes = |seed: u8| -> Vec<u8> {
            let mut out = vec![0u8; expert_bytes];
            for (row, chunk) in out.chunks_exact_mut(superblock_bytes).enumerate() {
                // Valid finite f16 d = 1.0 (0x3C00) and dmin = 0.5 (0x3800), plus distinct scales & qs per row.
                chunk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
                chunk[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
                for (i, b) in chunk[4..].iter_mut().enumerate() {
                    *b = seed
                        .wrapping_add((row as u8).wrapping_mul(13))
                        .wrapping_add((i as u8).wrapping_mul(7));
                }
            }
            out
        };
        let gate_disk = make_q4k_bytes(0x11);
        let up_disk = make_q4k_bytes(0x37);
        let down_disk = make_q4k_bytes(0x73);

        // Use the bank’s read engine to populate the mapped channel payload from disk.
        let tmp_path = std::env::temp_dir().join(format!(
            "magnitude_reordered_mma16_{}.bin",
            std::process::id()
        ));
        {
            let mut f_out = std::fs::File::create(&tmp_path).expect("create temp q4k file");
            f_out.write_all(&gate_disk).unwrap();
            f_out.write_all(&up_disk).unwrap();
            f_out.write_all(&down_disk).unwrap();
            f_out.sync_all().unwrap();
        }
        let make_stack = |offset: u64| crate::planning::StoredStack {
            experts: 1,
            parts: vec![crate::planning::StoredPart {
                path: tmp_path.clone(),
                offset,
                pitch: expert_bytes as u64,
                first: 0,
                bytes: expert_bytes as u64,
            }],
        };
        // Path 1: Normal resident import (`entries::repack_weight` gguf_q4_k -> q4k@mma16).
        let repack_k = device
            .prepare_kernel_with_regime::<entries::repack_weight::Entry>(
                &entries::repack_weight::Spec {
                    e: q4_k,
                    u: q4k_mma16,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("compile repack_weight gguf_q4_k -> q4k@mma16");
        let run_resident_import = |disk_bytes: &[u8]| -> Vec<u8> {
            let src_t = Tensor::from_host(&charges, q4_k, &[1, f, h], disk_bytes).unwrap();
            let dst_t = Tensor::zeros(&charges, q4k_mma16, &[1, f, h]).unwrap();
            let mut enc = DispatchEncoder::with_capacity(2, 0);
            enc.push_tensor("source", &src_t, false);
            enc.push_tensor("destination", &dst_t, true);
            seismic::step::enqueue(&device, &repack_k.bind_encoded(&enc).unwrap(), enc)
            .expect("enqueue repack_weight")
            .wait()
            .expect("wait repack_weight");
            dst_t.read_to_host().expect("read resident mma16")
        };
        let exp_gate_mma16 = run_resident_import(&gate_disk);
        let exp_up_mma16 = run_resident_import(&up_disk);
        let exp_down_mma16 = run_resident_import(&down_disk);
        assert_ne!(
            exp_gate_mma16, gate_disk,
            "q4k@mma16 resident layout must genuinely differ from stored gguf_q4_k layout"
        );

        // Path 2: Real miss landing (`routed_land` with SG/SU/SD = gguf_q4_k, UG/UU/UD = q4k@mma16).
        let land_k = device
            .prepare_kernel_with_regime::<entries::routed_land::Entry>(
                &entries::routed_land::Spec {
                    sg: q4_k,
                    su: q4_k,
                    sd: q4_k,
                    ug: q4k_mma16,
                    uu: q4k_mma16,
                    ud: q4k_mma16,
                    has_file_ticket: true,
                    has_gate_dst: true,
                    precision: PrecisionContract::default(),
                },
                RowRegime::Decode,
            )
            .expect("prepare routed_land gguf_q4_k -> q4k@mma16");

        let to_i32_bytes = |vals: &[i32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let transport = crate::experts::transport::ExpertTransport::new_registry_only();
        let file_ring = transport
            .stream_rings()
            .ring(crate::experts::stream_ring::RingKind::FileLanding);
        let planes = crate::experts::transport::FileLandingPlanes {
            staging_gate: Some(Tensor::shared(&charges, q4_k, &[1, f, h]).unwrap()),
            staging_up: Tensor::shared(&charges, q4_k, &[1, f, h]).unwrap(),
            staging_down: Tensor::shared(&charges, q4_k, &[1, h, f]).unwrap(),
            landing_meta: Tensor::from_host(
                &charges,
                Element::i32(),
                &[1, 2],
                &to_i32_bytes(&[0, target_slot as i32]),
            )
            .unwrap(),
            landed_slots: Tensor::from_host(
                &charges,
                Element::i32(),
                &[m, k],
                &to_i32_bytes(&[target_slot as i32]),
            )
            .unwrap(),
        };
        planes.stage_from_stacks(
            &[&make_stack(0), &make_stack(expert_bytes as u64), &make_stack((2 * expert_bytes) as u64)],
            &[0],
        ).expect("read all stored experts directly into mapped planes");
        std::fs::remove_file(&tmp_path).unwrap();
        let (lease, owner) = planes.signal_and_bind(&file_ring).unwrap();
        let key = lease.key();
        file_ring
            .instance()
            .publish_prefix(key, 1, false, true)
            .expect("publish Ready");

        let bank_eg = Tensor::zeros(&charges, q4k_mma16, &[s_bank, f, h]).unwrap();
        let bank_eu = Tensor::zeros(&charges, q4k_mma16, &[s_bank, f, h]).unwrap();
        let bank_ed = Tensor::zeros(&charges, q4k_mma16, &[s_bank, h, f]).unwrap();
        let sources =
            Tensor::from_host(&charges, Element::i32(), &[m, k], &to_i32_bytes(&[-1])).unwrap();
        let mut land_enc = DispatchEncoder::with_capacity(8, 0);
        land_enc.push_dim("L", 1);
        land_enc.push_dim("V", 1);
        land_enc.push_dim("TR", 0);
        land_enc.push_lease("file_ticket", &lease);
        land_enc.push_opt_tensor("gate_dst", Some(&bank_eg), true);
        land_enc.push_tensor("up_dst", &bank_eu, true);
        land_enc.push_tensor("down_dst", &bank_ed, true);
        land_enc.push_tensor("sources", &sources, true);
        seismic::step::enqueue(&device, &land_k.bind_encoded(&land_enc).unwrap(), land_enc)
        .expect("enqueue routed_land mma16")
        .wait()
        .expect("wait routed_land mma16");

        let slot_bytes = exp_gate_mma16.len();
        let got_gate = &bank_eg.read_to_host().unwrap()[target_slot * slot_bytes..(target_slot + 1) * slot_bytes];
        let got_up = &bank_eu.read_to_host().unwrap()[target_slot * slot_bytes..(target_slot + 1) * slot_bytes];
        let got_down = &bank_ed.read_to_host().unwrap()[target_slot * slot_bytes..(target_slot + 1) * slot_bytes];
        assert_eq!(got_gate, exp_gate_mma16.as_slice(), "routed_land gate q4k@mma16 must match resident import byte-for-byte");
        assert_eq!(got_up, exp_up_mma16.as_slice(), "routed_land up q4k@mma16 must match resident import byte-for-byte");
        assert_eq!(got_down, exp_down_mma16.as_slice(), "routed_land down q4k@mma16 must match resident import byte-for-byte");

        assert_eq!(file_ring.instance().complete_device_signal(lease), 1);
        drop(owner);
    }

    #[test]
    fn post_norm_residual_fuses_with_next_sublayer_and_reduces_launches() {
        use crate::native::step::fuse_step_graph_with_regions;
        use crate::programs::decoder::builder::build_target_step_graph_with_specs;
        use crate::programs::decoder::state::{
            BlockWeightIndex, EmbeddingTable, OutputWeights, TargetWeights,
            WeightBinding, WEIGHT_ALLOC_ID_BASE,
        };
        use crate::programs::decoder::{RowClass, SelectionMode};
        use crate::{
            DenseBinding, DenseScales, EmbeddingBinding, FeedForwardProgramSlot, MixerProgramSlot,
            ReadoutBinding, ReadoutHead, ShortConvBinding, ShortConvShape, SublayerTail,
            TargetBlockProgramSlot, TargetProgramPlan,
        };
        use magnitude_family_contracts::{
            ActivationDType, ActivationFunction, Block, Decoder, DenseFfn, EmbeddingScale,
            EntryForm, ExitForm, ExitNorm, FeedForwardUp, InputNorm, Operator, OutputForm,
            ResidualForm, RmsNorm, ShortConv, Sublayer, WeightDescriptor,
        };
        use seismic::kernel::DeviceId;
        use seismic::{Charges, DType, Element, Tensor};
        use seismic::kernel::FormedRegionCompileCache;

        let hidden = 64u64;
        let inter = 128u64;
        let vocab = 32u64;
        let conv_width = 4u64;
        let f16 = Element::f16();

        let weight = |name: &str, shape: &[u64]| WeightDescriptor {
            name: name.to_owned(),
            shape: shape.to_vec(),
            transforms: Vec::new(),
        };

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
                    output: OutputForm::PostNorm(RmsNorm {
                        weight: weight(&format!("b{i}.sc_post_norm"), &[hidden]),
                        epsilon: 1e-6,
                    }),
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
                    output: OutputForm::PostNorm(RmsNorm {
                        weight: weight(&format!("b{i}.ffn_post_norm"), &[hidden]),
                        epsilon: 1e-6,
                    }),
                },
            ],
        };

        let decoder = Decoder {
            activation_dtype: ActivationDType::F16,
            hidden,
            vocabulary: vocab,
            context_limit: 128,
            residual: ResidualForm::Single,
            entry: EntryForm {
                embedding: weight("embed", &[vocab, hidden]),
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks: vec![make_block(0), make_block(1)],
            exit: ExitForm {
                norm: ExitNorm::Rms(RmsNorm {
                    weight: weight("out_norm", &[hidden]),
                    epsilon: 1e-6,
                }),
                output: weight("lm_head", &[vocab, hidden]),
                softcap: None,
                unpadded_vocabulary: None,
            },
        };

        let make_block_slot = || {
            TargetBlockProgramSlot::new(
                MixerProgramSlot::ShortConv(ShortConvBinding {
                    shape: ShortConvShape {
                        hidden,
                        channels: hidden,
                        convolution_width: conv_width,
                    },
                    norm: f16,
                    input_gate: f16,
                    value: f16,
                    output_gate: f16,
                    output: f16,
                    activation: f16,
                    tail: SublayerTail::PostNorm {
                        norm: f16,
                        scaled: false,
                    },
                }),
                Some(FeedForwardProgramSlot::Dense(DenseBinding {
                    features: inter,
                    norm: f16,
                    gate: Some(f16),
                    up: f16,
                    down: f16,
                    activation: f16,
                    function: 0,
                    limit: None,
                    tail: SublayerTail::PostNorm {
                        norm: f16,
                        scaled: false,
                    },
                    scales: DenseScales::default(),
                })),
            )
        };

        let plan = TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            vec![make_block_slot(), make_block_slot()],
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

        let device = open_cpu_device();
        let charges = Charges::tally(&device);
        let mut next_id = WEIGHT_ALLOC_ID_BASE;
        let emb_t = Tensor::zeros(&charges, f16, &[vocab, hidden]).unwrap();
        let norm_t = Tensor::zeros(&charges, f16, &[hidden]).unwrap();
        let head_t = Tensor::zeros(&charges, f16, &[vocab, hidden]).unwrap();
        let w_hh = Tensor::zeros(&charges, f16, &[hidden, hidden]).unwrap();
        let w_ih = Tensor::zeros(&charges, f16, &[inter, hidden]).unwrap();
        let w_hi = Tensor::zeros(&charges, f16, &[hidden, inter]).unwrap();
        let w_conv = Tensor::zeros(&charges, Element::f32(), &[hidden, conv_width]).unwrap();

        let mut sublayers = HashMap::new();
        let mut blocks_idx = Vec::new();
        for b in 0..2u32 {
            let mut roles = Vec::new();
            let mut ins = |sublayer: u32, kind: WeightKind, t: &Tensor| {
                let role = WeightRole {
                    scope: WeightScope::TargetSublayer(SublayerIndex { block: b, sublayer }),
                    kind,
                };
                sublayers.insert(
                    role,
                    WeightBinding::from_tensors(t, None, None, &mut next_id),
                );
                roles.push(role);
            };
            ins(0, WeightKind::InputNorm, &norm_t);
            ins(0, WeightKind::ShortConvInputGate, &w_hh);
            ins(0, WeightKind::ShortConvOutputGate, &w_hh);
            ins(0, WeightKind::ShortConvValue, &w_hh);
            ins(0, WeightKind::RecurrentConvolution, &w_conv);
            ins(0, WeightKind::RecurrentOutput, &w_hh);
            ins(0, WeightKind::PostNorm, &norm_t);
            ins(1, WeightKind::InputNorm, &norm_t);
            ins(1, WeightKind::DenseGate, &w_ih);
            ins(1, WeightKind::DenseUp, &w_ih);
            ins(1, WeightKind::DenseDown, &w_hi);
            ins(1, WeightKind::PostNorm, &norm_t);
            blocks_idx.push(BlockWeightIndex {
                block: b as usize,
                roles,
            });
        }

        let weights = TargetWeights {
            embedding: WeightBinding::from_tensors(&emb_t, None, None, &mut next_id),
            embedding_table: EmbeddingTable::whole(),
            entry_norm: None,
            blocks: blocks_idx,
            sublayers,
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

        let row_class = RowClass::Decode { segments: 1 };
        let (unfused_graph, scratch_specs, layout) = build_target_step_graph_with_specs(
            DeviceId(0),
            &decoder,
            &plan,
            None,
            row_class,
            Demand::LOGITS,
            SelectionMode::default_for(&plan, row_class, Demand::LOGITS),
            0,
            &[],
            false,
        )
        .expect("build PostNorm step graph");

        let precision = PrecisionContract::Exact;
        let mut region_specs = build_target_region_specs(
            &decoder,
            &plan,
            RegionWeights::Bound(&weights, &[None, None], None),
            &layout,
            &precision,
            false,
            unfused_graph.nodes().len(),
            None,
        )
        .expect("build PostNorm region specs");
        region_specs.filter_externally_used_scratch_slots(&unfused_graph);

        // Verify post_norm_residual nodes are wired (not blocked by singleton_barrier)
        // to their adjacent next-sublayer consumers:
        // - block 0 mixer_tail -> block 0 ffn.expand (dense_expand)
        // - block 0 ffn_tail -> block 1 mixer.project (short_conv_project)
        // - block 1 mixer_tail -> block 1 ffn.expand (dense_expand)
        for (idx, tail_opt) in [
            (0usize, layout.blocks[0].mixer_tail),
            (0usize, layout.blocks[0].ffn_tail),
            (1usize, layout.blocks[1].mixer_tail),
        ] {
            let tail = tail_opt.expect("PostNorm tail node must exist");
            let spec = &region_specs.entry_specs[tail.0 as usize];
            assert!(
                !spec.barrier_flags.has_cross_step_publish,
                "block {idx} post_norm_residual {tail:?} must NOT stamp singleton_barrier"
            );
            assert!(
                spec.shared_input_key.is_some(),
                "block {idx} post_norm_residual {tail:?} must share key with next sublayer"
            );
        }

        // Compile fused regions vs forced-singleton baseline through the real Option C pipeline.
        let mut fused_cache = FormedRegionCompileCache::default();
        let fused_plan = fuse_step_graph_with_regions(
            &device,
            &unfused_graph,
            &scratch_specs,
            &region_specs.entry_specs,
            &region_specs.wire_to_scratch_slot,
            row_class.regime(),
            row_class.rows() as u32,
            &precision,
            Default::default(),
            &mut fused_cache,
        )
        .expect("PostNorm fused step graph must compile cleanly without Infeasible");

        let mut singleton_specs = region_specs.entry_specs.clone();
        for spec in &mut singleton_specs {
            spec.barrier_flags = OpBarrierFlags {
                has_cross_step_publish: true,
                ..OpBarrierFlags::default()
            };
            spec.shared_input_key = None;
            spec.port_wires.clear();
        }
        let mut singleton_cache = FormedRegionCompileCache::default();
        let singleton_plan = fuse_step_graph_with_regions(
            &device,
            &unfused_graph,
            &scratch_specs,
            &singleton_specs,
            &HashMap::new(),
            row_class.regime(),
            row_class.rows() as u32,
            &precision,
            Default::default(),
            &mut singleton_cache,
        )
        .expect("singleton baseline must compile cleanly");

        let fused_regions = fused_plan.region_plan().regions.len();
        let singleton_regions = singleton_plan.region_plan().regions.len();
        let fused_launches = fused_plan.region_plan().kernel_launch_count();
        let singleton_launches = singleton_plan.region_plan().kernel_launch_count();

        // Verify zero `CrossStepPublish` cuts remain on the wired `post_norm_residual -> next_sublayer`
        // boundaries (any remaining cut is purely the cost model deciding whether to couple
        // `post_norm_residual` with the next sublayer's RMSNorm prologue, never an artificial barrier).
        let wired_post_norm_tails: Vec<usize> = [
            layout.blocks[0].mixer_tail,
            layout.blocks[0].ffn_tail,
            layout.blocks[1].mixer_tail,
        ]
        .into_iter()
        .flatten()
        .map(|id| id.0 as usize)
        .collect();
        for cut in &fused_plan.region_plan().partition_plan().cuts {
            if wired_post_norm_tails.contains(&cut.after_node_idx) {
                assert!(
                    !matches!(
                        cut.reason,
                        seismic::step::PartitionCutReason::CrossStepPublish
                    ),
                    "wired post_norm_residual node {} must not have artificial CrossStepPublish cut: {:?}",
                    cut.after_node_idx,
                    cut
                );
            }
        }
        assert!(
            fused_regions < singleton_regions,
            "expected fused regions ({fused_regions}) < singleton regions ({singleton_regions})"
        );
        assert!(
            fused_launches <= singleton_launches,
            "expected fused kernel launches ({fused_launches}) <= singleton launches ({singleton_launches})"
        );
    }
}

#[test]
fn observed_history_counts_only_traversed_keys_and_keeps_physical_columns() {
    let mut domain = DomainTablePack::with_capacity(0, 3);
    domain.push_row(0, &[[3, 5], [8, 9]], [0, 1]);
    domain.push_row(1, &[[2, 4]], [0, 2]);
    domain.push_row(2, &[], [0, 0]);
    // Cached metadata is not evidence when it differs from the actual ranges.
    domain.context_lengths.fill(99);
    let geometry = |d: &DomainTablePack, rows| {
        HistoryDomainsView::Packed(std::slice::from_ref(d)).geometry(0, rows, 8)
    };
    use seismic::measure::pricing::HistoryTraversal::Segmented;
    let (columns, mixed) = geometry(&domain, 3).unwrap();
    assert_eq!(columns, 8);
    assert_eq!([0, 1, 2].map(|row| mixed.at(row, 3)), [Some(4), Some(4), Some(0)]);
    let Segmented { cached, fresh, nested } = mixed else { panic!("missing physical traversal") };
    assert!(!nested);
    assert_eq!(&*cached[0], &[2, 1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&*fresh, &[1, 2, 0]);
    domain.visible_offsets[1] = u32::MAX;
    assert!(geometry(&domain, 1).is_err());
    assert_eq!(geometry(&DomainTablePack::with_capacity(0, 0), 1).unwrap().1.at(0, 1), Some(0));
    let mut prefix = DomainTablePack::with_capacity(0, 2);
    prefix.push_row(0, &[[4, 6]], [0, 1]);
    prefix.push_row(1, &[[4, 6]], [0, 2]);
    assert!(matches!(geometry(&prefix, 2).unwrap().1, Segmented { nested: true, .. }));
    prefix.visible_ranges[1] = [8, 10];
    assert!(matches!(geometry(&prefix, 2).unwrap().1, Segmented { nested: false, .. }));
}

#[test]
fn mechanical_ir_barrier_derivation_matches_declared_effects() {
    // 1. Pure compute entry (`post_norm_residual`): zero barriers.
    let pure_flags = derive_entry_barrier_flags(
        entries::post_norm_residual::Entry::SOURCE_MODULE,
        entries::post_norm_residual::Entry::ENTRY_NAME,
        &[],
    );
    assert_eq!(pure_flags, OpBarrierFlags::default());

    // 2. Intra-entry `BatchLocal` publish (`gated_delta`, `ngram_inject`) followed by
    //    compute loops: must NOT set `has_cross_step_publish` (stays fusible).
    let gd_flags = derive_entry_barrier_flags(
        entries::gated_delta::Entry::SOURCE_MODULE,
        entries::gated_delta::Entry::ENTRY_NAME,
        &[],
    );
    assert!(!gd_flags.has_cross_step_publish);
    assert!(!gd_flags.has_ring_protocol);

    // 3. Ring protocol entries (`routed_land`, `routed_site_request`):
    //    must derive `has_ring_protocol` and `has_sync_or_event_barrier`,
    //    and `routed_site_request` (which publishes before signaling) derives `has_cross_step_publish`.
    let land_flags = derive_entry_barrier_flags(
        entries::routed_land::Entry::SOURCE_MODULE,
        entries::routed_land::Entry::ENTRY_NAME,
        &[],
    );
    assert!(land_flags.has_ring_protocol);
    assert!(land_flags.has_sync_or_event_barrier);

    let req_flags = derive_entry_barrier_flags(
        entries::routed_site_request::Entry::SOURCE_MODULE,
        entries::routed_site_request::Entry::ENTRY_NAME,
        &[],
    );
    assert!(req_flags.has_ring_protocol);
    assert!(req_flags.has_sync_or_event_barrier);
    assert!(req_flags.has_cross_step_publish);

    // 4. Synthetic IR checks: terminal cross-step publish, collective, host return,
    //    and comment-immunity (comments containing `publish`/`all_reduce` must be ignored).
    let synthetic = r#"
        fn pure_with_comments(x: &[4] f32, y: &mut [4] f32) {
            // publish(y); all_reduce(x, y); ring.signal(0, 0, 0);
            par for i in 0..4 { y[i] = x[i]; }
        }
        fn terminal_pub(x: &[4] f32, y: &mut [4] f32) {
            par for i in 0..4 { y[i] = x[i]; }
            publish(y);
        }
        fn collective_op(x: &[4] f32, y: &mut [4] f32) {
            all_reduce(x, y);
        }
        fn host_scalar(x: &[4] f32) -> f32 {
            x[0]
        }
    "#;
    assert_eq!(
        derive_entry_barrier_flags(synthetic, "pure_with_comments", &[]),
        OpBarrierFlags::default()
    );
    let term_flags = derive_entry_barrier_flags(synthetic, "terminal_pub", &[]);
    assert!(term_flags.has_cross_step_publish);
    assert!(!term_flags.has_ring_protocol);

    let coll_flags = derive_entry_barrier_flags(synthetic, "collective_op", &[]);
    assert!(coll_flags.has_collective);

    let host_flags = derive_entry_barrier_flags(synthetic, "host_scalar", &[]);
    assert!(host_flags.has_external_host_read);

    // 5. External state effect on port wire derives `has_external_host_read`.
    let ext_wire_flags = derive_entry_barrier_flags(
        synthetic,
        "pure_with_comments",
        &[(
            "out".to_owned(),
            RegionPortWire::External {
                name: "host_notice".to_owned(),
                is_mut: true,
                escaped_external: true,
                has_external_state_effect: true,
            },
        )],
    );
    assert!(ext_wire_flags.has_external_host_read);
}

#[test]
fn bound_dense_output_publishes_unit_stream_dims_when_uninjected() {
    let region = RegionEntries::default();
    let plain = entries::dense_output::Spec {
        a: Element::bf16(),
        dw: Element::bf16(),
        has_inject: false,
        has_down_scale: false,
        has_down_bound: false,
        precision: PrecisionContract::Exact,
    };
    let plain_entry = region.bound_dense_output(&plain, Vec::new());
    assert_eq!(plain_entry.bindings.known_dims.get("SN"), Some(&1));
    assert_eq!(plain_entry.bindings.known_dims.get("IN"), Some(&0));

    let injected = entries::dense_output::Spec {
        has_inject: true,
        ..plain
    };
    let injected_entry = region.bound_dense_output(&injected, Vec::new());
    assert_eq!(injected_entry.bindings.known_dims.get("SN"), None);
    assert_eq!(injected_entry.bindings.known_dims.get("IN"), None);
}

#[test]
fn filter_externally_used_scratch_slots_preserves_shared_qkv_for_attention() {
    use seismic::kernel::{
        ComposedStepGraphBuilder, NodeWorkloadMetrics, ScratchSlotSpec, ScratchWriteSpec,
        StepLaunchNode, StepNodeKind, WriteCoverageProof,
    };

    let qkv = ScratchSlotId(0);
    let ffn = ScratchSlotId(1);
    let mut builder = ComposedStepGraphBuilder::new();
    builder
        .add_scratch_slot(ScratchSlotSpec {
            id: qkv,
            byte_len: 4096,
            align_bytes: 256,
            geometry: crate::native::step::dense_geometry_key(100, Element::f32(), &[1024]),
        })
        .unwrap();
    builder
        .add_scratch_slot(ScratchSlotSpec {
            id: ffn,
            byte_len: 8192,
            align_bytes: 256,
            geometry: crate::native::step::dense_geometry_key(101, Element::f32(), &[2048]),
        })
        .unwrap();
    let kernel_node = |id: u32,
                       preds: Vec<StepNodeId>,
                       reads: Vec<ScratchSlotId>,
                       writes: Vec<ScratchSlotId>| StepLaunchNode {
        id: StepNodeId(id),
        name: format!("node_{id}"),
        device: seismic::DeviceId(0),
        predecessors: preds,
        pdl_eligible: false,
        kind: StepNodeKind::KernelLaunch {
            scratch_reads: reads,
            scratch_writes: writes
                .into_iter()
                .map(|slot| ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                })
                .collect(),
            external_writes: Vec::new(),
            cascade_groups: Vec::new(),
            cert_inputs: Vec::new(),
            lease_transitions: Vec::new(),
            indirect_grid: None,
        },
        workload: NodeWorkloadMetrics::default(),
    };
    builder.add_node(kernel_node(0, Vec::new(), Vec::new(), vec![qkv])).unwrap();
    builder
        .add_node(kernel_node(1, vec![StepNodeId(0)], vec![qkv], vec![ffn]))
        .unwrap();
    builder
        .add_node(kernel_node(2, vec![StepNodeId(1)], vec![ffn], Vec::new()))
        .unwrap();
    // Unwired attention layer reading/writing `qkv` directly (no `port_wires`).
    builder
        .add_node(kernel_node(3, vec![StepNodeId(2)], vec![qkv], vec![qkv]))
        .unwrap();
    let graph = builder.finalize().expect("finalize test graph");

    let qkv_vid = RegionValueId(1);
    let ffn_vid = RegionValueId(2);
    let make_spec = |wires: Vec<(String, RegionPortWire)>| RegionEntrySourceSpec {
        source: "",
        entry_name: "stub".into(),
        bindings: Default::default(),
        precision: PrecisionContract::Exact,
        port_wires: wires,
        barrier_flags: OpBarrierFlags::default(),
        shared_input_key: None,
        parallel_domain: ParallelDomainSummary::default(),
        resource_estimate: EntryResourceEstimate::default(),
    };
    let wire = |value_id: RegionValueId, is_producer: bool, byte_size: u64| {
        RegionPortWire::Intermediate {
            value_id,
            is_producer,
            byte_size,
            escaped_external: false,
            has_implicit_or_inverse_consumer: false,
            has_external_state_effect: false,
        }
    };
    let mut specs = TargetRegionSpecs {
        entry_specs: vec![
            make_spec(vec![("out".into(), wire(qkv_vid, true, 4096))]),
            make_spec(vec![
                ("in".into(), wire(qkv_vid, false, 4096)),
                ("out".into(), wire(ffn_vid, true, 8192)),
            ]),
            make_spec(vec![("in".into(), wire(ffn_vid, false, 8192))]),
            make_spec(Vec::new()),
        ],
        wire_to_scratch_slot: HashMap::from([(qkv_vid, qkv), (ffn_vid, ffn)]),
        elidable_wire_tags: HashMap::new(),
    };
    specs.filter_externally_used_scratch_slots(&graph);
    assert!(
        !specs.wire_to_scratch_slot.contains_key(&qkv_vid),
        "qkv has an unwired attention user and must not remain in wire_to_scratch_slot"
    );
    assert_eq!(
        specs.wire_to_scratch_slot.get(&ffn_vid),
        Some(&ffn),
        "exclusively wired ffn slot must remain eligible"
    );
}
