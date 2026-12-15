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

use serde::{Deserialize, Serialize};
use std::fmt;

/// Why a scalar rate, time, or fraction fails its domain invariant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InvalidRate {
    /// Expected a finite strictly positive number (`> 0.0`).
    NotPositive(f64),
    /// Expected a finite non-negative number (`>= 0.0`).
    NegativeOrNonFinite(f64),
    /// Expected a finite probability / fraction in `[0.0, 1.0]`.
    OutOfUnitInterval(f64),
}

impl fmt::Display for InvalidRate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPositive(v) => write!(f, "expected a finite strictly positive value, got {v}"),
            Self::NegativeOrNonFinite(v) => write!(f, "expected a finite non-negative value, got {v}"),
            Self::OutOfUnitInterval(v) => write!(f, "expected a finite value in [0, 1], got {v}"),
        }
    }
}

impl std::error::Error for InvalidRate {}

/// Finite strictly positive `f64` (`> 0.0`), enforced by construction and serde validation.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct PositiveF64(f64);

impl PositiveF64 {
    pub const fn new(value: f64) -> Option<Self> {
        if value.is_finite() && value > 0.0 {
            Some(Self(value))
        } else {
            None
        }
    }

    pub const fn try_new(value: f64) -> Result<Self, InvalidRate> {
        match Self::new(value) {
            Some(v) => Ok(v),
            None => Err(InvalidRate::NotPositive(value)),
        }
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for PositiveF64 {
    type Error = InvalidRate;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value).ok_or(InvalidRate::NotPositive(value))
    }
}

impl From<PositiveF64> for f64 {
    fn from(value: PositiveF64) -> Self {
        value.0
    }
}

/// Finite non-negative `f64` (`>= 0.0`), enforced by construction and serde validation.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct NonNegativeF64(f64);

impl NonNegativeF64 {
    pub const ZERO: Self = Self(0.0);

    pub const fn new(value: f64) -> Option<Self> {
        if value.is_finite() && value >= 0.0 {
            Some(Self(value))
        } else {
            None
        }
    }

    pub const fn try_new(value: f64) -> Result<Self, InvalidRate> {
        match Self::new(value) {
            Some(v) => Ok(v),
            None => Err(InvalidRate::NegativeOrNonFinite(value)),
        }
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for NonNegativeF64 {
    type Error = InvalidRate;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value).ok_or(InvalidRate::NegativeOrNonFinite(value))
    }
}

impl From<NonNegativeF64> for f64 {
    fn from(value: NonNegativeF64) -> Self {
        value.0
    }
}

/// Finite fraction / probability in `[0.0, 1.0]`, enforced by construction and serde validation.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct UnitRate(f64);

impl UnitRate {
    pub const ZERO: Self = Self(0.0);
    pub const ONE: Self = Self(1.0);

    pub const fn new(value: f64) -> Option<Self> {
        if value.is_finite() && value >= 0.0 && value <= 1.0 {
            Some(Self(value))
        } else {
            None
        }
    }

    pub const fn try_new(value: f64) -> Result<Self, InvalidRate> {
        match Self::new(value) {
            Some(v) => Ok(v),
            None => Err(InvalidRate::OutOfUnitInterval(value)),
        }
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for UnitRate {
    type Error = InvalidRate;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value).ok_or(InvalidRate::OutOfUnitInterval(value))
    }
}

impl From<UnitRate> for f64 {
    fn from(value: UnitRate) -> Self {
        value.0
    }
}

/// Explicit exogenous live observation carrying a named, auditable cold-start prior
/// instead of a silent `Option` / `.unwrap_or(...)` default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiveObservation<T> {
    /// Not yet observed during live execution; carries the explicit cold-start prior.
    Unobserved { prior: T },
    /// Observed during live execution.
    Observed(T),
}

impl<T> LiveObservation<T> {
    pub const fn unobserved(prior: T) -> Self {
        Self::Unobserved { prior }
    }

    pub const fn observed(value: T) -> Self {
        Self::Observed(value)
    }

    pub const fn is_observed(&self) -> bool {
        matches!(self, Self::Observed(_))
    }

    pub const fn as_observed(&self) -> Option<&T> {
        match self {
            Self::Observed(value) => Some(value),
            Self::Unobserved { .. } => None,
        }
    }

    pub const fn value(&self) -> &T {
        match self {
            Self::Observed(value) | Self::Unobserved { prior: value } => value,
        }
    }
}

impl<T: Copy> LiveObservation<T> {
    pub const fn copied(self) -> T {
        match self {
            Self::Observed(value) | Self::Unobserved { prior: value } => value,
        }
    }
}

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

pub use bank::{BankPrices, PassLayers, PathRecords, Prior, PriorOverflow, ResidencyBounds, ROUTED_TILE_ROWS, WorkloadRates};
pub use census::{Census, ClassQuote, HistoryDepth, HistoryDomain, Launches, LayerCall, RoutedCall, RoutedKind, StepLaunches};
pub use compute::{step_seconds, ExpertPass, HostReads, HostStorageAccess};
pub use expert_lines::{
    CpuLines, CpuLinesError, CpuOffload, DiscreteHost, Exposed, ExpertLines, GpuLines, Hits,
    HostLines, HostTier, HostTopologyError, LandingLine, LineError, Miss, Moves, Nanoseconds,
    Pass, PassLine, PolicyLayout, RowCost, RowLine, Sample, ServedMisses, Site, SiteLines,
    TierTransfer,
};
pub use launch::{
    DraftLaunch, DraftStatus, FreshLagModel, FrontRoutes, HeldFraction, LaunchPrices, Speculation,
    TargetCensus,
};
pub use lines::{FileLine, ReadLine, RecordLine};
pub use miss_model::MissModel;
pub use placement::{
    apportion_weighted, attention_q_head_align, expected_attention_kv_range,
    partition_experts, partition_recurrent_heads, solve_placement,
    validate_attention_head_partition,
    validate_attention_q_range_for_layer, validate_expert_partition,
    validate_recurrent_head_partition, validate_streamed_expert_cover, AttentionLayerGeometry,
    AttentionLayers,
    AttentionOutputProjection, AttentionPlacement, BreakEvenAnalysis, CalibratedDevice,
    CutSearchReport, CutSubclass, DeviceCapability, DeviceFfnResidency, DeviceRates,
    DiscoveryDevice, EmptyAttentionLayers, ExpertIntermediate, ExpertOwnedPrice, ExpertOwnership,
    ExpertPlacement, FfnGating, FfnPlacement, FullModelOverlap, IndexRange, LinkCurve, LinkRegime,
    MinStreamedBank, MixerArch, ModelGeometry, MoeArch, MoeGeometry, MoeResidencyMode,
    PhysicalWeightLayers, PlacementError, PlacementInput, PlacementObligation, PlacementPlan,
    RankCutSlot, RecurrentGeometry, RecurrentPlacement, ReplicatedPrefill, RoutingAssumption,
    RoutingScenario, RowClassDispatch, SharedExpertOwner, SingleGpuComparison, SpareVramEntry,
    SpareVramKind, SpareVramOrder, StreamedRangeError, StreamedTransferRate, SublayerPlacement,
    VocabPlacement, WorkloadMix, WorkloadPrior, DISPATCH_ROW_CLASSES,
    LINK_REGIME_CROSSOVER_BYTES, VOCAB_BITMASK_ALIGN,
};
pub use regime::{
    pipeline_front_stall_saved, BankVram, Bytes, BytesPerSecond, DemandStall, Form,
    FreshTail, HostMemoryDomain, Needed, NeededByForm, PathAdmission,
    PathQueueSnapshot, PathTerm, ReadAdmission, ReadObligation, Regime, RegimeEvidence,
    RegimeObligation, Seconds, SecondsPerByte,
    StallObservation, StandObservation, UnobservedStallPolicy,
    VerifyOverhead, VerifyRoutes, VramWorkingSet, Waste,
};
pub use speculative::{
    expected_tokens, prior_expected_tokens, sigma_prior, DraftCensus, DraftMethod, DraftWidthCensus,
    SpeculativePrice, SpeculativeRate,
};
pub use step::{LayerLoad, LayerRun, Lead, ReadAhead, StepInputs, StepTime};
pub use terms::{ContentionDomain, InterconnectKind, MeshContentionDomain, MeshTerms, PathKind, ResourceTerms, Terms};
pub use streamed::{
    step_inputs, BankSaturation, DecodePrice, DecodeRouting, FormSeconds,
    HeldSlots, LayerReads, LiveDecode, RoutingModel, StreamedLayer, StreamedLayers,
    StreamedPartition, StreamedStep,
};
pub use wall_model::{
    CeCrossover, CeLatency, CeLatencySource, DECODE_STAGE_SLOTS_MAX, SmStageRate, SmStageSource,
    StageVramBudget, TierServicePriceError, TierServicePrices, WallModel, decode_stage_slots_for,
};

#[cfg(test)]
mod tests;
