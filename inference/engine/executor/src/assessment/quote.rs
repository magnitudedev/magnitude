//! Pure analytical step quoting and atomic per-device VRAM reservation.
//!
//! Wires `seismic_runtime::v2::quote` (`StepQuote`, `VramLedger`,
//! `VramReservation`, `reserve_multi_device_step`) into executor assessment
//! with zero live-serving feedback loops or telemetry state.

use std::sync::Arc;

pub use seismic_lang::v2::DeviceId;
pub use seismic_runtime::hardware_profile::HardwareProfile;
pub use seismic_runtime::v2::{
    ComposedStepGraph, MultiDeviceReserveOutcome, ReserveOutcome, StepQuote, StepQuoteError,
    VramLedger, VramReservation, reserve_multi_device_step,
};
pub use seismic_schedule::v2::collective::LinkCurve;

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

/// Compute a pure analytical [`StepQuote`] for `device` against `ledger`'s
/// current generation, from its cached [`HardwareProfile`], finalized
/// [`ComposedStepGraph`], static [`StepMemoryFootprint`], and optional
/// multi-GPU [`LinkCurve`].
///
/// Deterministic, side-effect-free, and carries zero live-serving feedback.
pub fn quote_step(
    ledger: &VramLedger,
    profile: &HardwareProfile,
    graph: &ComposedStepGraph,
    footprint: StepMemoryFootprint,
    link_curve: Option<&LinkCurve>,
) -> Result<StepQuote, StepQuoteError> {
    StepQuote::analyze(
        ledger.device(),
        profile,
        graph,
        footprint.resident_weight_bytes,
        footprint.kv_slab_bytes,
        footprint.activation_bytes,
        footprint.total_tokens,
        link_curve,
        ledger.generation(),
    )
}

/// Atomically reserve VRAM on `ledger` for a previously computed [`StepQuote`],
/// failing closed on capacity shortfall (`Infeasible`) or concurrent ledger
/// mutation (`Stale`).
pub fn reserve_step(ledger: &Arc<VramLedger>, quote: &StepQuote) -> ReserveOutcome {
    ledger.reserve_step_vram(quote)
}

/// Atomically reserve VRAM across multiple heterogeneous devices for a
/// multi-rank step, releasing all reservations if any rank is `Infeasible`
/// or `Stale`.
pub fn reserve_multi_device(
    requests: &[(&Arc<VramLedger>, &StepQuote)],
) -> MultiDeviceReserveOutcome {
    reserve_multi_device_step(requests)
}

/// Create a fresh per-device [`VramLedger`] bounded by `total_vram_bytes`.
pub fn device_vram_ledger(device: DeviceId, total_vram_bytes: u64) -> Arc<VramLedger> {
    VramLedger::new(device, total_vram_bytes)
}
