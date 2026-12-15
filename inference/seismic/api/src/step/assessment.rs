//! Read-only projections of selected execution and conditional demand.
pub use crate::measure::links::LinkCurve;
pub use seismic_runtime::compile_bridge::device_spec_from_topology;
pub use seismic_runtime::execution::assessment::{
    DeviceFloorReport, InspectionTarget, PlanningTarget, QuoteCache,
    RegionMmaVerification, RegionQuote, StepMemoryFootprint, backend_of_device_spec,
    estimated_weight_floor, quote_region_entries, quote_region_entries_cached,
    quote_region_entries_with_scan_visits, quote_step,
};
pub use seismic_runtime::execution::dispatch::VerifiedOfflineBufferSlot;

/// Bind a CPU-backed inspection against the declared target's launch limits.
/// This yields diagnostic and replay data only.
pub fn verify_bind_and_launch_limits_offline(
    device: &crate::Device,
    device_spec: &crate::DeviceSpec,
    formed: &crate::kernel::FormedCompiledKernel,
    args: &crate::kernel::DispatchArgs<'_>,
) -> Result<seismic_runtime::execution::dispatch::VerifiedOfflineLaunch, crate::kernel::DispatchError>
{
    seismic_runtime::execution::dispatch::verify_bind_and_launch_limits_offline(
        device.inner(),
        device_spec,
        formed,
        args,
    )
}
