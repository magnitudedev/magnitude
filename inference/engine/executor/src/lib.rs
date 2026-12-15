//! Family-neutral model execution contracts and implementations.

#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]
#![cfg_attr(
    test,
    allow(
        clippy::large_stack_frames,
        reason = "libtest's generated main holds a description of each of the crate's tests in its one frame"
    )
)]

/// The executor's build identity for persisted decisions.
pub const fn executor_build() -> &'static str {
    env!("MAGNITUDE_EXECUTOR_BUILD")
}

pub mod assessment;
mod completion;
mod device_resources;
mod device_table;
pub mod diagnostics;
pub mod watched;
pub mod workload;
mod domain;
#[cfg(any(test, feature = "fixtures"))]
pub use domain::fixtures;
mod error;
mod execution_path;
mod experts;
pub use experts::{
    GroupLend as ExpertGroupLend, ExpertCosts, GroupCost as PromptGroupCost, GroupLayer as PromptGroupLayer, LayerTimeline as PromptLayerTimeline, Span as PromptSpan, StepTimeline as PromptStepTimeline, LayerCost as ExpertLayerCost, LayerExperts,
    RecordedRoutes, RoutedStep, SITE_TERM_NAMES, SiteServed, StepCost as ExpertStepCost, STEP_TRACE as EXPERT_STEP_TRACE, LayerCurve, MissCurve, RoutedRead,
};
#[cfg(feature = "expert-routing")]
pub use experts::{Recency as EvictionRecency, replay as replay_routing};
mod host_tables;
mod import_transforms;
mod inventory;
mod kernel_cache;
mod lanes;
pub mod memory;
pub mod mesh;
pub mod offline_verify;
pub use mesh::{
    definition_for_readout_prepare, definition_for_readout_prepare_with_owned,
    resolve_readout_vocab, AxisSlice, ConditioningOverlay, CopyEnginePrefillSchedule, PrefillDecision,
    DeviceGroup, LayerRouterCapture, MeshShardPlan, MeshStepOutput, MeshStepTiming,
    MeshVerifyOutput, PipelinedPrefillFault, RankReadoutVocab, RankRouterCapture, RankShardPlan,
    RouterForceMask, RouterProbeConfig, ShardedDrafterRuntime, ShardedMeshExecutor,
    ShardedRankInit, ShardedVisionRuntime,
};
mod native;
#[cfg(test)]
mod ngram_steps_tests;
#[cfg(test)]
mod windowed_conveyor_tests;
#[cfg(any(test, feature = "fixtures"))]
mod test_support;
mod operation;
pub use operation::LaunchWork;
mod operators;
mod planning;
pub mod programs;
mod progressive;
mod shortlist;
mod slot_directory;
mod storage_thread;
mod two_row;
mod stored_table;
mod streamed_table;
pub use programs::{
    Chain, CommitSpan, CompletedHeadWork, CompletedImportWork, CompletedStateWork, CompletedTargetWork,
    CompletedVisionWork, GraphError, HeadProgram, ImportProgram,
    PreparedDraftGraphs, PreparedDrafterGraphs, PreparedHeadGraphs, PreparedStateCopies,
    PreparedVisionGraphs,
    StateProgram, TargetOutput, TargetProgram, VisionProgram,
};
pub mod platform;
mod process;
pub use process::{main, main_with_setup};
mod residency;
pub mod settle;
mod resident_weights;
mod resources;

pub use completion::{Completed, Completion, CompletionWake};
pub use experts::derived::{import_host_slots, import_slots, import_slots_with_demand};
/// A process whose footprint a grant is credited by (`memory::ledger::Grant`).
pub use seismic::ProcessId;
#[doc(hidden)]
pub use planning::DirectoryForm;
pub use stored_table::{Prefetched, TableWaits};
#[doc(hidden)]
pub use stored_table::{RowRange, StoredSlots, StoredTable};
pub use device_resources::{
    ConditioningRange, ConditioningRef, FeatureRef, ImageRef, LogitsRef, ResourceDomain,
    ResourceError, WeakFeatureRef,
};
pub use domain::{
    MEMORY_TRACE, BankHolding, BankResize, BankResized, BankStep, DrafterYieldSignal, Followed,
    FrontPending, FrontRegime, MemoryStanding, StreamedVerifyPrior,
    TwoRowPricing, Yielded, TableResidency, DeviceReader, LoadRoom, MachineReading, DomainError,
    DomainRequirements, DomainReservation, ExecutorDomain, Unchained,
    ExpertMeasures, LoadCosts, LoadMeasures, ExpertCover, ExpertResidency, ExpertResizes, HeldBy, HostResidency, ThreadHeld, OptionalComponent,
    ExpertTargets, HeadFlight, LaunchDuration, LoadCharge, MemoryRead, MemoryReading, MemoryResponse, NativeFamily, OpenRequirements,
    PendingOperationOutcome, PhysicalDecision, PrimingCompletionFlight, ProgramFamily,
    ReservedResources, ResumeState, RunningBegun, RunningPressure, StateBindings, StateBytes, StoreAllocation, StoreStateBytes, SubmitFailure, operations_require_head, request_slot_bytes,
    TargetContinuation, TargetFlight, TargetHostTiming, TrafficHold, VisionFlight, SizingFigures, SizingTerm, SizingTerms,
};
#[cfg(any(test, feature = "fixtures"))]
pub use domain::{SlotRelease, StateShrink, StateYield};
pub use error::{
    CapacityError, DeviceError, InvariantError, PlanError, ResourceKind, ResourceMeasure,
    SubmitError, UnstreamedExperts, WeightReadError,
};
pub use execution_path::ExecutionPath;
pub use inventory::{KernelSpecialization, PlannedKernels, kernel_inventory};
pub use kernel_cache::{
    DEFAULT_KERNEL_CACHE_BYTES, KernelCache, KernelCacheError, PreparationKey,
};
pub use lanes::ConditioningSlice;
pub use lanes::{
    DeviceFeatures, FrontFeatures, FrontReads, HeadConditioning, HeadLaunchCore, HeadLaunchInputs,
    HeadState, ImportLaunchCore,
    ImportLaunchInputs, ResidentWeightSlot, SlotGuess, StateLaunchCore, StateLaunchInputs, StateWork,
    TargetHistoryRead, TargetHostSlot, TargetLaunchCore, TargetLaunchInputs, TargetLaunchWorkspace, TargetReads,
    TargetSlot, TargetSlotsIter, TargetTokens, ValidatedHeadLaunch, ValidatedImportLaunch, ValidatedStateLaunch,
    ValidatedTargetLaunch, ValidatedVisionLaunch, VisionLaunchCore, VisionLaunchInputs,
};
pub use magnitude_batching::{self as batching, Demand, LaunchClass};
pub use native::{
    AttestedPrograms, CatalogError, CatalogFailure, NumericalProfile, ResolvedNumericalProfile,
    QualificationCase, QualificationReport, ReloadableComponents,
    FormationReport, MEASUREMENT_ERROR_RATE, MIN_SAMPLE_SECONDS,
    STANDARD_TUNING_BUDGET, TuningContext, TuningEvent, TuningObserver, TuningRoom, RoomNow,
    TuningSettings, TuningWeightSource, UnpreparedUnits, UnreportedTuning, ZeroTuningWeights,
};
pub use operation::{
    AheadVerdict, ChainEntry, CommittedClass, DraftForm, DraftShape, ExecutableKind, FeatureReader, FeatureRows, FeatureSpan, FrontKind, FrontRow, FrontRows, Guess, GuessKind, HeadFeatures,
    HeadPhase, Operation, OperationError, Outcome, Priming, RequestId,
    ResourceDomainId, RowResult, Rows, Sampling, SelectSpec, Selected, Shaping, TokenId, WorkKind,
};
pub use two_row::{BuiltForm, CHAINED_ROWS, FrontGrant, FrontPass, TwoRowDecode, fronted_requests};
pub use operators::routed::{
    Expansion, ExpertScales, GeneralRoutedBinding, GeneralRoutedScales, GeneralRoutedShape,
};
pub use operators::short_conv::{ShortConvBinding, ShortConvShape};
pub use operators::state_space::{StateSpaceBinding, StateSpaceScales, StateSpaceShape};
pub use operators::streams::{BlockStreams, InjectingSite, LowRankGeometry, MixSite, StreamsBinding};
pub use operators::vision::{VisionEntry, VisionKernel};
pub use planning::{
    growth_target,
    ArtifactComponent, ArtifactComponentKind, AssessmentFit, AssessmentFitVerdict,
    AssessmentGraphResourceBounds, AssessmentHeaderBounds, AssessmentMemoryBounds, TargetGraphBounds, UndraftedBounds, VisionGraphBounds, VisionGraphRuntimeBounds,
    AssessmentMemoryCharge, AssessmentMemoryTerms, AttentionBinding, AttentionShape, StoreDemands, device_supports_streamed_experts, prompt_places_at,
    RoundingArgs,
    BackendPlan,
    BankAllocation, BankBinding, BankSubstrate, BankTier, ConveyorCarrier, ExpertBankPlan, Holding, HostTier, StoredPart, StoredStack,
    CONVERSATION_CHECKPOINTS, CPU_IMAGE_CELLS, CapabilityPlan, ComponentPlan, ComponentSelection,
    price_table_allocations, startup_state_bytes_with_priced_tables,
    ConvolutionBinding, ConvolvedLayerBinding, CorrectorBinding, CorrectorLayerBinding,
    DenseBinding, DenseBranchBinding, DenseScales, DeviceProcessBytes, ProcessReservationBasis, DraftBlockBinding,
    bank_growth_device_claim_bytes, device_claim_bytes_for_allocations,
    DraftProgramPlan, DrafterProgramPlan, DraftWidths,
    BankForm, ChargedDraft, EmbeddingBinding, EntryNormBinding, ExecutionPlan, ExecutionPlanDraft, ExecutionPlanner, FeaturesBinding, FloorForms, HeldForm, HeldBound, HeldCharge, Placed, Unplaced, WeightBound,
    FeedForwardProgramSlot, FlightDepth, GraphSlots, HeadBinding, HeadProgramPlan, HostProcessBytes,
    CandidatePool, CandidatesBinding, HostTablePlan, ImportProgramSlot, IndexerBinding,
    LowRankQueryBinding, PickedBinding,
    PooledBinding, MAX_DRAFT_PROPOSALS, MAX_IMAGE_CELLS, MarkovBinding,
    MixerProgramSlot, ModelLoadPlan, NGramBinding, NGramGateForm, NGramTaps, NoBank, MemoryBudget, MeshBudget, PlanForm, StoreBudget, WholeFit, SlotCharge, ParallelBinding,
    PassLaunches, PlanForms, PlanPrices, PlanSteps, PerLayerBinding, PerLayerEntryBinding, PlannedDevice, PlannedMethod, ProgramPlan, StreamedPrefillCosts,
    ReadoutBinding, ReadoutClassChoice, ReadoutHead, RecurrentBinding, RecurrentForm, ResolvedPolicy,
    ResourceBytes, ResourceCapacity, ResourceLimits, StepAllowances, EVALUATION_PREFILL_ROWS, PrefillAllowance, ResourcePlan, ResourcePlanner, RoutedBinding,
    AbsorbedQueryBinding, AbsorbedQueryShape, GroupedOutputBinding, GroupedOutputShape, ScalableWeight, SealedGraphHostBytes,
    SelectionBinding, SelectionKeysBinding, SelectionShape, SelectorBinding,
    SharedHeadProgramPlan, StartupSlots, StateCapacityPlan, StateProgramPlan, StateResourcePlan,
    StateStorePlan, SublayerTail, TapProgramPlan, TargetBlockProgramSlot, TargetProgramPlan,
    TensorOperations, VisionProgramPlan, WeightPlacement, WeightPlan, WeightScalePlan, WeightStorageIdentity,
    draft_ladder, draft_proposals, held_storage, image_cell_limit, max_image_cells, resident_element, resident_elements, resident_layout, source_element,
    scaled_source_element, stored_weights,
};

/// Whether this executor runs `definition` with its draft head selected.
pub fn head_admitted(definition: &magnitude_family_contracts::ModelDefinition) -> bool {
    definition.head.is_some() && operators::admit(definition, true).is_ok()
}
pub use residency::{
    ComponentLoader, ImportArtifactTensor, ResidentWeight, Stored, StoredTensor, WeightImportError,
};
pub use experts::{LoadComplete, LoadPools};
pub use residency::{ImportReport, ResidencyStore};
pub use storage_thread::Releases;
pub use resident_weights::{
    ResidencyError, ResidentHead, ResidentOutput, ResidentPlanes, ResidentRoles, ResidentTarget,
    ResidentVision,
};
pub use resources::{
    AllocatedResources, AllocationError, GraphOutputTensor, ImportWorkspaceLease,
    OutputLease, SlotPool, WorkspaceLease, PoolClass,
    ResourceAllocator, SlotsReleased, ProgramStorage,
    VisionPool,
};
