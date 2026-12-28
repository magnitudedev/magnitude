//! The cost model: what every launch of a loaded model costs on this
//! machine, from plain data alone, so pricing has one owner.
//!
//! - **The census** ([`census`]): one launch's calls by kind, each kind's
//!   work and launches, and its multiplicity: the cost model's input
//!   contract.
//! - **Launches** ([`compute`]): a census's launches priced kind by kind by
//!   Seismic's per-call formula ([`seismic_measure::pricing`]), and a
//!   routed pass over a streamed layer's experts ([`ExpertPass`]).
//! - **Launch prices** ([`launch`]): a load's launches in each form it
//!   decodes in ([`LaunchPrices`]).
//! - **Misses** ([`expert_lines`], `miss_model`, [`step`], [`streamed`]):
//!   where a missed expert is computed ([`ExpertLines::serve`], also the
//!   route's live assignment rule), the generic miss model, the one step
//!   model, and a streamed plan's decode step over them
//!   ([`StreamedLayers`]).
//! - **Bank prices** ([`bank`]): what a plan prices its bank's slots and
//!   its prompt passes with under the workload prior ([`BankPrices`]).
//! - **Lines** ([`lines`]): the read, record and landing lines the misses
//!   take.
//! - **Terms** ([`terms`]): a streamed decode token's busy seconds on each
//!   resource, the GPU's pass, every path and every in-place tier
//!   ([`Terms`]), which every streamed price reads.
//! - **The regime** ([`regime`]): the form and depth of a streamed decode
//!   pass, front rows or verify rows ([`Form`]), whichever takes least a
//!   token emitted, from its resident pass at each depth, the misses its
//!   ranking makes at each depth of foresight, every other term's seconds a
//!   miss and moves nothing used, the stall of misses nothing named in
//!   time, the verify rows' stand rates and the host turn a verify pass
//!   leaves the GPU idle ([`Regime`]).

pub mod bank;
pub mod census;
pub mod compute;
pub mod expert_lines;
pub mod launch;
pub mod lines;
mod miss_model;
pub mod placement;
pub mod regime;
pub mod speculative;
pub mod step;
pub mod streamed;
pub mod terms;
pub mod wall_model;

pub use bank::{BankPrices, PassForm, PassLayers, PathRecords, Prior, PriorOverflow, ROUTED_TILE_ROWS, WorkloadRates};
pub use census::{Census, Kind, LayerCall, LaunchCounts, RoutedCall, RoutedKind};
pub use compute::{step_seconds, ExpertPass, HostReads};
pub use expert_lines::{
    BusBaseline, CpuLines, CpuLinesError, Exposed, ExpertLines, GpuLines, Hits, HostLines, LandingLine, LineError, Miss, Moves, Nanoseconds, Pass, PassLine,
    PolicyLayout, RowCost, RowLine, Sample, ServedMisses, Site, SiteLines,
};
pub use launch::{FrontRoutes, LaunchPrices, TargetCensus};
pub use lines::{FileLine, ReadLine, RecordLine};
pub use miss_model::MissModel;
pub use placement::{
    apportion_weighted, attention_q_head_align, break_even, expected_attention_kv_range,
    partition_experts, partition_recurrent_heads, partition_recurrent_heads_rect,
    price_expert_owned, solve_placement, validate_attention_head_partition,
    validate_attention_q_range_for_layer, validate_expert_partition,
    validate_recurrent_head_partition, validate_recurrent_head_partition_rect,
    AttentionLayerGeometry,
    AttentionPlacement, BreakEvenAnalysis, DeviceCapability, DeviceFfnResidency, ExpertOwnedPrice,
    ExpertPlacement, FfnPlacement, IndexRange, LinkCurve, LinkRegime, ModelGeometry, MoeGeometry,
    PhysicalWeightLayers, PlacementError, PlacementInput, PlacementPlan, PlacementShortage,
    RateSource,
    RecurrentGeometry, RecurrentPlacement, RowClassDispatch, SpareVramEntry, SpareVramKind,
    SpareVramOrder, SublayerPlacement, VocabPlacement, WorkloadPrior, DISPATCH_ROW_CLASSES,
    LINK_REGIME_CROSSOVER_BYTES, VOCAB_BITMASK_ALIGN,
};
pub use regime::{
    pipeline_front_stall_saved, Bytes, BytesPerSecond, Form, Needed, NeededByForm, PathAdmission,
    PathQueueSnapshot, PathTerm, ReadAdmission, Regime, Seconds, SecondsPerByte, VerifyOverhead,
    VerifyRoutes, VramWorkingSet, Waste,
};
pub use speculative::{
    expected_tokens, prior_expected_tokens, sigma_prior, DraftCensus, DraftMethod, DraftWidthCensus,
    SpeculativePrice, SpeculativeRate,
};
pub use step::{LayerLoad, LayerRun, Lead, ReadAhead, StepInputs, StepTime};
pub use terms::{ContentionDomain, InterconnectKind, MeshContentionDomain, MeshTerms, PathKind, ResourceTerms, Terms};
pub use streamed::{step_inputs, DecodePrice, FormSeconds, HeldSlots, LayerReads, LiveDecode, StreamedLayer, StreamedLayers, StreamedPartition, StreamedStep};
pub use wall_model::{CeLatency, DECODE_STAGE_SLOTS_MAX, TierServicePrices, WallModel, decode_stage_slots_for};

#[cfg(test)]
mod tests;
