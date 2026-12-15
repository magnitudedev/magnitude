//! Metadata-only model assessment.
//!
//! Assessment projects an allocation-free execution plan from headers.
//! Memory fit comes from [`assess`]. Decode speed uses the conditional
//! selected schedule for each row class and visible history ([`launches`]).
//! Uncomposed workloads use a call forecast ([`demand`], [`executor_costs`]).
//! No model is loaded and nothing runs on a device during assessment. A
//! streamed decode is priced from the plan's structure through the one step
//! model ([`streamed`]), on the machine's stored figures and the one generic
//! miss model; a load prices its own bank on the same step, beside what its
//! decode read this session ([`DecodePrice`]). What the
//! measurement job measures is assessment's standing requests, fixed per
//! backend, then what loads request of it at runtime ([`requests`]).

pub mod assess;
#[cfg(test)]
mod catalog;
#[cfg(test)]
pub(crate) mod draft_census;
pub mod cost;
pub mod demand;
pub mod estimate;
pub mod executor_costs;
#[cfg(test)]
pub(crate) mod fixtures;
pub mod launches;
#[cfg(feature = "machine-line")]
pub mod line;
pub mod misses;
#[cfg(test)]
mod parity;
#[cfg(test)]
mod target_outlines;
pub use seismic_threads::pool;
pub mod priced;
pub mod requests;
pub mod stage_timer;
pub mod streamed;
pub mod streaming;
pub mod streaming_costs;
#[cfg(test)]
mod vision_classes;
#[cfg(any(test, feature = "fixtures"))]
pub mod synthetic;

pub use assess::{
    assess_execution_fit, assess_execution_fit_with_priced_bank, decode_demand, draft_demand,
    estimate_execution, launch_prices, lookahead, execution_memory_charge, execution_memory_charge_for_budget, PricedBankContext,
    StructuralCharge, prepare_execution_assessment, AssessmentRequest,
    ColdSource, DomainFit, ExecutionAssessment, ExecutionFit, ExecutionShortfall, ExpertShares,
    FileOnly, MemoryBreakdown, ModelPlacement, PreparedDemands, PreparedExecutionAssessment,
    Residency,
};
pub use demand::{format_of, layout_of, Call, DecodeDemand, DraftDemand, DraftWidthDemand};
pub use estimate::{
    estimate_decode, estimate_decode_speculative, expert_pass, performance_depths,
    PerformanceEstimate,
};
pub use executor_costs::{
    ChainCost, CostWalk, Derived, ExecutorCosts, ExecutorCostsError, FormatRates, Held, HistoryCosts,
    MatrixCosts, MeasuredCost, Measurement, Placement, Placements, Required, RouteCosts, StoreScope,
    StoredCosts, WeightRate, Whose, HISTORY_LAYOUTS, MEASUREMENT_SECONDS,
};
pub use launches::{Kernel, Launches};
#[cfg(feature = "machine-line")]
pub use line::{Line, MachineLine, MachineLineError, Operand, Peak, Rate, Rows, Stream, Sweep};
pub use cost::{copy_hits, copy_nanoseconds, tier_read_lines, expert_lines, host_lines, BankLines, Beside, HostLinesError, StoredCpuSite, POLICY_LAYOUT};
pub use priced::Priced;
pub(crate) use streaming_costs::CpuForm;
#[cfg(feature = "machine-line")]
pub use requests::line_outstanding;
pub use requests::{MeasurementPhase, Outstanding, PendingPrices, PointRequest, PointRequests, SiteRequest, Waiter};
pub use streamed::{streamed_layers, StreamedError, StreamedFigures};
pub use misses::{Anticipated, HintCounts, LayerStep, TableCurve, TableRange};
pub use streaming::{
    GroupLayerTerms, GroupUnion, Notice, Stages,
};
pub use streaming_costs::{
    CeilingError, ConvertCosts, ConvertForm, MemoryCosts, MemoryError,
    CONVERTED_RECORDS,
    CpuCosts, GraphMemory, RequestReads, StorageCosts, StorageError, TierCopyCosts, TierCopyError, TierCopyPoint, StoredVolume, VolumeCosts,
};

pub use crate::inventory::TargetKernelCache;
use crate::GraphError;
use std::fmt;

/// A failed assessment retains its stage and the underlying diagnosis.
#[derive(Clone, Debug, PartialEq)]
pub enum AssessmentError {
    /// A memory charge needs a standing measurement.
    Pending(PendingPrices),
    /// The model's plans could not be derived from its headers.
    Plan(String),
    /// Header-derived demand is inconsistent with the plans.
    Demand(String),
    /// The measured profile cannot price a requested operation.
    Price(seismic::measure::pricing::PriceError),
    /// The model's graphs could not be built on the planned backend.
    Graph(GraphError),
    /// The load's kernel inventory could not be formed on the backend.
    Catalog(crate::CatalogError),
    /// The backend has no native implementation of an entry the load
    /// prepares.
    Unimplemented {
        entry: &'static str,
        backend: seismic::BackendName,
    },
    /// A memory observation or fit bound could not be established.
    Memory(String),
}

impl fmt::Display for AssessmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pending(prices) => prices.fmt(formatter),
            Self::Plan(message) => write!(formatter, "assessment planning failed: {message}"),
            Self::Price(error) => error.fmt(formatter),
            Self::Demand(message) => write!(formatter, "assessment demand failed: {message}"),
            Self::Graph(error) => {
                write!(formatter, "assessment graph construction failed: {error}")
            }
            Self::Memory(message) => write!(formatter, "assessment memory bound failed: {message}"),
            Self::Catalog(error) => write!(formatter, "assessment demand failed: {error}"),
            Self::Unimplemented { entry, backend } => write!(
                formatter,
                "assessment demand failed: `{entry}` has no native implementation for {}",
                backend.as_str()
            ),
        }
    }
}

impl From<crate::PlanError> for AssessmentError {
    fn from(error: crate::PlanError) -> Self {
        match error {
            crate::PlanError::Pending(prices) => Self::Pending(prices),
            crate::PlanError::Price(error) => Self::Price(error),
            other => Self::Plan(other.to_string()),
        }
    }
}

impl std::error::Error for AssessmentError {}

impl From<seismic::measure::pricing::PriceError> for AssessmentError {
    fn from(error: seismic::measure::pricing::PriceError) -> Self {
        Self::Price(error)
    }
}
