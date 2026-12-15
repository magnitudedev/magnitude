//! Quote only finalized graphs. Header dimensions do not imply a launch schedule.
use crate::execution::{ComposedStepGraph, StepQuote, StepQuoteError};
use seismic_operand::DevicePhysics;
use seismic_lang::program::DeviceId;
use seismic_schedule::planning::collective::LinkCurve;

/// Pure analytical memory footprint inputs for quoting one device's step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepMemoryFootprint {
    /// Resident model weights and static buffers on this device.
    pub resident_weight_bytes: u64,
    /// KV / slab / recurrent state bytes live on this device for this step.
    pub kv_slab_bytes: u64,
    /// Non-aliased step activation / I/O bytes.
    pub activation_bytes: u64,
    /// Number of tokens processed by this step.
    pub total_tokens: u32,
}

/// Compute a pure analytical [`StepQuote`] for `device` from its measured
/// [`DevicePhysics`], finalized [`ComposedStepGraph`], static
/// [`StepMemoryFootprint`], and optional multi-GPU [`LinkCurve`].
///
/// Deterministic, side-effect-free, and carries zero live-serving feedback or
/// admission state.
pub fn quote_step(
    device: DeviceId,
    physics: &DevicePhysics,
    graph: &ComposedStepGraph,
    footprint: StepMemoryFootprint,
    link_curve: Option<&LinkCurve>,
) -> Result<StepQuote, StepQuoteError> {
    StepQuote::analyze(
        device,
        physics,
        graph,
        footprint.resident_weight_bytes,
        footprint.kv_slab_bytes,
        footprint.activation_bytes,
        footprint.total_tokens,
        link_curve,
    )
}
