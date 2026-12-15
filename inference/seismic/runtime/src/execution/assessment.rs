//! Read-only demand and emission observations for an explicitly selected target.
//! No backing store, submission permit or mutable plan leaves this boundary.

mod analytical;
mod mma;

pub use analytical::{
    StepMemoryFootprint, quote_step,
};
pub use mma::RegionMmaVerification;
pub use seismic_schedule::DeviceFloorReport;

use super::{CompilationError, ComposedStepGraph, DeviceSpec, RegionEntrySourceSpec, RowRegime};
use seismic_lang::precision::PrecisionContract;
use seismic_measure::pricing::{MissingServiceRates, PriceError, SelectedEstimate};
use seismic_schedule::planning::partition::GlobalPartitionSearchResult;
use std::collections::BTreeMap;

pub use super::step_graph::builder::PlanningTarget;

/// The same selected DAG supplies total demand, service gaps, and source ownership.
/// Its alternatives and physical actions stay private to the compiler.
pub struct RegionQuote(GlobalPartitionSearchResult);

impl RegionQuote {
    /// Includes conversions outside the source regions.
    pub fn total_launch_count(&self) -> u64 {
        self.0.total_launch_count as u64
    }

    pub fn conditional_quote(&self) -> Result<SelectedEstimate, PriceError> {
        self.0.conditional_quote()
    }

    pub fn missing_rates(&self) -> MissingServiceRates {
        self.0.winning_cost.service_load.missing
    }

    pub fn predicted_us(&self) -> Result<f64, PriceError> {
        self.0.winning_cost.predicted_us()
    }

    /// One item per region kernel, including shared kernels. Its origins refer
    /// to the caller's original logical node indices, in the selected order.
    pub fn kernel_origins(&self) -> impl Iterator<Item = impl Iterator<Item = usize> + '_> + '_ {
        self.0.plan.regions.iter().flat_map(|group| {
            let winner = self.0.winning_region_alternative(group.region_idx);
            winner.launch_units.iter().map(move |unit| {
                unit.owned_origins
                    .iter()
                    .map(move |origin| group.node_indices[origin.entry_instance.0 as usize])
            })
        })
    }

    /// Excludes conversions. Compare with the formed region kernel count.
    pub fn kernel_launch_count(&self) -> usize {
        self.kernel_origins().count()
    }
}

/// Reusable static-span admission and `PlanGraph` cache across repeated
/// [`quote_region_entries_cached`] queries at the same row class and varying
/// KV histories (evicting dynamic-history domains after each call).
#[derive(Default)]
pub struct QuoteCache(super::step_graph::builder::QuoteAdmissions);

pub fn quote_region_entries<'a, S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    target: impl Into<PlanningTarget<'a>>,
    precision: &PrecisionContract,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    graph: Option<&ComposedStepGraph>,
) -> Result<RegionQuote, CompilationError> {
    quote_region_entries_with_scan_visits(
        entries,
        regime,
        batch_m,
        target,
        precision,
        history_tokens,
        &BTreeMap::new(),
        graph,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn quote_region_entries_cached<'a, S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    target: impl Into<PlanningTarget<'a>>,
    precision: &PrecisionContract,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    graph: Option<&ComposedStepGraph>,
    cache: &mut QuoteCache,
) -> Result<RegionQuote, CompilationError> {
    super::step_graph::builder::plan_region_entries_with_scan_visits_cached(
        entries,
        regime,
        batch_m,
        target,
        precision,
        history_tokens,
        &BTreeMap::new(),
        graph,
        &mut cache.0,
    )
    .map(RegionQuote)
}

/// Quote region entries carrying both attention KV [`ObservedHistory`](seismic_measure::pricing::ObservedHistory)
/// and type-distinct ragged recurrent [`RecurrentScanVisits`](seismic_measure::pricing::RecurrentScanVisits).
#[allow(clippy::too_many_arguments)]
pub fn quote_region_entries_with_scan_visits<'a, S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    target: impl Into<PlanningTarget<'a>>,
    precision: &PrecisionContract,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    scan_visits: &BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>,
    graph: Option<&ComposedStepGraph>,
) -> Result<RegionQuote, CompilationError> {
    super::step_graph::builder::plan_region_entries_with_scan_visits(
        entries,
        regime,
        batch_m,
        target,
        precision,
        history_tokens,
        scan_visits,
        graph,
    )
    .map(RegionQuote)
}

/// An unscoped weight estimate uses calibrated [`DevicePhysics`](seismic_operand::DevicePhysics),
/// supplying no compulsory traffic bound and no measurement of a particular execution.
pub fn estimated_weight_floor(
    physics: &seismic_operand::DevicePhysics,
    dram_bytes: u64,
    measured_ns: Option<(f64, f64)>,
) -> DeviceFloorReport {
    seismic_schedule::device_floor_report(
        physics,
        seismic_schedule::DeviceFloorInput::Estimate {
            dram_bytes,
            measured_ns,
        },
        &[],
    )
}

/// The compiler's backend interpretation of an inspection profile.
pub fn backend_of_device_spec(spec: &DeviceSpec) -> seismic_lang::registry::BackendName {
    crate::compile_bridge::backend_name_from_device_spec(spec)
}

/// Declared facts for a cold assessment. Each variant accepts only the
/// corresponding backend's properties. Omitted properties use its floor.
/// This supplies neither a device handle nor measured execution evidence.
///
/// NOTE: Kept available outside `#[cfg(any(test, feature = "fixtures"))]` only
/// while `magnitude-executor::offline_verify` (lines 516, 606, 661, 716, 735)
/// still constructs preset offline targets through `InspectionTarget`. Once
/// `offline_verify` migrates to discovered `DeviceSpec`, gate this enum under
/// `#[cfg(any(test, feature = "fixtures"))]`.
pub enum InspectionTarget {
    Cuda {
        properties: Option<seismic_lang::device::cuda::Properties>,
        capability: (u16, u16),
    },
    Metal {
        properties: Option<seismic_lang::device::metal::Properties>,
        tensor_operations: bool,
    },
    Vulkan(Option<seismic_lang::device::vulkan::Properties>),
    X86Baseline(Option<seismic_lang::device::cpu::Properties>),
}

impl InspectionTarget {
    pub fn spec(self) -> DeviceSpec {
        use crate::compile_bridge;
        use seismic_lang::device::DeviceProperties;
        match self {
            Self::Cuda {
                properties,
                capability,
            } => compile_bridge::cuda_device_spec_from_props(
                properties.map(DeviceProperties::Cuda),
                Some(capability),
            ),
            Self::Metal {
                properties,
                tensor_operations,
            } => compile_bridge::metal_device_spec_from_props(
                properties.map(DeviceProperties::Metal),
                tensor_operations,
            ),
            Self::Vulkan(properties) => compile_bridge::vulkan_device_spec_from_props(
                properties.map(DeviceProperties::Vulkan),
            ),
            Self::X86Baseline(properties) => {
                compile_bridge::x86_64_baseline_device_spec(properties.map(DeviceProperties::Cpu))
            }
        }
    }
}
