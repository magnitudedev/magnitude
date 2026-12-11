//! Pure analytical `StepQuote` & atomic per-device `VramReservation` (`runtime::v2::quote`).
//!
//! # Design contract
//! - **100% pure analytical** from cached [`HardwareProfile`] + finalized
//!   [`ComposedStepGraph`] + optional [`LinkCurve`].
//! - **ZERO live-serving feedback loops**, zero moving averages, zero telemetry
//!   feedback state — deterministic, side-effect-free, and completes in `< 5 ms`
//!   (typically tens of microseconds).
//! - **Atomic fail-closed VRAM reservation:** [`VramLedger::reserve_step_vram`]
//!   atomically checks ledger generation (`Stale`) and available capacity
//!   (`Infeasible`) before granting an RAII [`VramReservation`] handle whose
//!   `Drop` automatically releases reserved bytes.
//! - **Heterogeneous multi-GPU:** Each [`DeviceId`] owns its own [`VramLedger`]
//!   and [`StepQuote`], with [`reserve_multi_device_step`] providing all-or-nothing
//!   atomic reservation across `P = 2..8` ranks.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use seismic_lang::v2::DeviceId;
use seismic_schedule::v2::collective::LinkCurve;

use crate::hardware_profile::HardwareProfile;

use super::step_graph::{ComposedStepGraph, StepNodeId, StepNodeKind};

/// Errors returned while computing a pure analytical [`StepQuote`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepQuoteError {
    InvalidHardwareProfile(String),
    VramOverflow,
    CollectiveCostError(String),
}

/// Pure analytical VRAM + latency quote for one device's execution of a step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepQuote {
    pub device: DeviceId,
    /// Resident model weights / static buffers on this device.
    pub resident_weight_bytes: u64,
    /// KV / slab / recurrent state bytes live on this device for this step.
    pub kv_slab_bytes: u64,
    /// Exact peak aliased scratch arena bytes from [`ComposedStepGraph::scratch_arena_bytes`].
    pub scratch_bytes: u64,
    /// Non-aliased step activation / I/O bytes.
    pub activation_bytes: u64,
    /// Exact total peak VRAM bytes (`resident + kv_slab + scratch + activation`).
    pub peak_vram_bytes: u64,
    /// Analytical critical-path step latency in microseconds.
    pub predicted_latency_us: f64,
    /// Analytical throughput in tokens/sec (`total_tokens * 1e6 / predicted_latency_us`).
    pub predicted_tok_per_s: f64,
    /// Number of tokens processed by this step.
    pub total_tokens: u32,
    /// Ledger generation observed when quoting (used for staleness detection on reserve).
    pub ledger_generation: u64,
}

impl StepQuote {
    /// Compute a pure analytical [`StepQuote`] for `device` from its cached
    /// [`HardwareProfile`], finalized [`ComposedStepGraph`], static memory
    /// footprints, and optional multi-GPU [`LinkCurve`].
    #[allow(clippy::too_many_arguments)]
    pub fn analyze(
        device: DeviceId,
        profile: &HardwareProfile,
        graph: &ComposedStepGraph,
        resident_weight_bytes: u64,
        kv_slab_bytes: u64,
        activation_bytes: u64,
        total_tokens: u32,
        link_curve: Option<&LinkCurve>,
        ledger_generation: u64,
    ) -> Result<Self, StepQuoteError> {
        profile
            .validate()
            .map_err(StepQuoteError::InvalidHardwareProfile)?;

        let scratch_bytes = graph.scratch_arena_bytes();
        let peak_vram_bytes = resident_weight_bytes
            .checked_add(kv_slab_bytes)
            .and_then(|v| v.checked_add(scratch_bytes))
            .and_then(|v| v.checked_add(activation_bytes))
            .ok_or(StepQuoteError::VramOverflow)?;

        // Critical-path analytical DAG latency over nodes belonging to `device`.
        let mut finish_us: HashMap<StepNodeId, f64> = HashMap::with_capacity(graph.nodes().len());
        let mut critical_path_us: f64 = 0.0;
        let graph_captured = graph.is_graph_captured();
        let mut any_device_node = false;

        for &nid in graph.topo_order() {
            let node = graph.node(nid).expect("topo_order node exists");
            if node.device != device {
                continue;
            }
            any_device_node = true;

            let pred_done = node
                .predecessors
                .iter()
                .filter_map(|p| finish_us.get(p).copied())
                .fold(0.0f64, f64::max);

            let node_us = match &node.kind {
                StepNodeKind::KernelLaunch { .. } => {
                    let w = node.workload;
                    let compute_tflops = if w.uses_int8_tc {
                        profile
                            .tc_tflops_s8
                            .unwrap_or_else(|| profile.effective_compute_tflops())
                    } else if w.uses_tensor_core {
                        profile.effective_compute_tflops()
                    } else {
                        profile.vec_fp32_tflops
                    };
                    // 1 TFLOP/s = 10^6 ops/us; 1 GB/s = 10^3 B/us.
                    let t_compute = (w.flops as f64) / (compute_tflops * 1e6);
                    let t_dram = (w.dram_bytes as f64) / (profile.stream_bw_gb_s * 1e3);
                    let t_l2 = (w.l2_bytes as f64) / (profile.l2_bw_gb_s * 1e3);
                    let t_launch = if graph_captured {
                        0.0
                    } else {
                        profile.launch_overhead_us
                    };
                    t_compute.max(t_dram).max(t_l2) + t_launch
                }
                StepNodeKind::Collective {
                    op,
                    ranks,
                    payload_bytes,
                    exact_floor,
                    ..
                } => {
                    let world_size = ranks.len().max(1) as u32;
                    if world_size <= 1 {
                        0.0
                    } else {
                        let curve = link_curve.ok_or_else(|| {
                            StepQuoteError::CollectiveCostError(
                                "multi-rank collective requires LinkCurve for analytical StepQuote"
                                    .into(),
                            )
                        })?;
                        let (_, _, us) = curve
                            .select_best(*op, *payload_bytes, world_size, *exact_floor)
                            .map_err(|e| {
                                StepQuoteError::CollectiveCostError(format!("{e:?}"))
                            })?;
                        us
                    }
                }
            };

            let end_us = pred_done + node_us;
            finish_us.insert(nid, end_us);
            if end_us > critical_path_us {
                critical_path_us = end_us;
            }
        }

        // Captured graph pays one amortized launch overhead for the whole step.
        if graph_captured && any_device_node {
            critical_path_us += profile.launch_overhead_us;
        }

        let predicted_tok_per_s = if critical_path_us > 0.0 && total_tokens > 0 {
            (total_tokens as f64) * 1e6 / critical_path_us
        } else {
            0.0
        };

        Ok(StepQuote {
            device,
            resident_weight_bytes,
            kv_slab_bytes,
            scratch_bytes,
            activation_bytes,
            peak_vram_bytes,
            predicted_latency_us: critical_path_us,
            predicted_tok_per_s,
            total_tokens,
            ledger_generation,
        })
    }
}

// ---------------------------------------------------------------------------
// Atomic Per-Device VRAM Ledger & RAII VramReservation
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct VramLedgerState {
    capacity_bytes: u64,
    reserved_bytes: u64,
    generation: u64,
}

/// Thread-safe, per-device VRAM ledger backing atomic [`VramReservation`]s.
#[derive(Debug)]
pub struct VramLedger {
    device: DeviceId,
    state: Mutex<VramLedgerState>,
}

/// Outcome of [`VramLedger::reserve_step_vram`].
#[derive(Debug)]
pub enum ReserveOutcome {
    Reserved(VramReservation),
    Stale {
        device: DeviceId,
        quote_generation: u64,
        current_generation: u64,
    },
    Infeasible {
        device: DeviceId,
        requested_bytes: u64,
        available_bytes: u64,
        capacity_bytes: u64,
    },
}

/// RAII VRAM reservation handle. Dropping automatically releases reserved bytes
/// back to the owning [`VramLedger`].
#[derive(Debug)]
pub struct VramReservation {
    ledger: Arc<VramLedger>,
    reserved_bytes: u64,
    released: bool,
}

impl VramReservation {
    #[inline]
    pub fn device(&self) -> DeviceId {
        self.ledger.device
    }

    #[inline]
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Explicitly release this reservation early.
    pub fn release(mut self) {
        self.release_inner();
    }

    fn release_inner(&mut self) {
        if !self.released {
            self.released = true;
            let mut st = self.ledger.state.lock().expect("vram ledger lock");
            st.reserved_bytes = st.reserved_bytes.saturating_sub(self.reserved_bytes);
        }
    }
}

impl Drop for VramReservation {
    fn drop(&mut self) {
        self.release_inner();
    }
}

impl VramLedger {
    pub fn new(device: DeviceId, capacity_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            device,
            state: Mutex::new(VramLedgerState {
                capacity_bytes,
                reserved_bytes: 0,
                generation: 1,
            }),
        })
    }

    #[inline]
    pub fn device(&self) -> DeviceId {
        self.device
    }

    pub fn generation(&self) -> u64 {
        self.state.lock().expect("vram ledger lock").generation
    }

    pub fn capacity_bytes(&self) -> u64 {
        self.state.lock().expect("vram ledger lock").capacity_bytes
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.state.lock().expect("vram ledger lock").reserved_bytes
    }

    pub fn available_bytes(&self) -> u64 {
        let st = self.state.lock().expect("vram ledger lock");
        st.capacity_bytes.saturating_sub(st.reserved_bytes)
    }

    /// Update usable capacity (e.g. external memory pressure change) and bump
    /// ledger generation so stale quotes are rejected fail-closed.
    pub fn update_capacity(&self, new_capacity_bytes: u64) -> u64 {
        let mut st = self.state.lock().expect("vram ledger lock");
        st.capacity_bytes = new_capacity_bytes;
        st.generation = st.generation.wrapping_add(1);
        st.generation
    }

    /// Atomically validate `quote.ledger_generation` and available capacity, reserving
    /// `quote.peak_vram_bytes` or failing closed with `Stale` / `Infeasible`.
    pub fn reserve_step_vram(self: &Arc<Self>, quote: &StepQuote) -> ReserveOutcome {
        let mut st = self.state.lock().expect("vram ledger lock");
        if quote.ledger_generation != st.generation {
            return ReserveOutcome::Stale {
                device: self.device,
                quote_generation: quote.ledger_generation,
                current_generation: st.generation,
            };
        }
        let available = st.capacity_bytes.saturating_sub(st.reserved_bytes);
        if quote.peak_vram_bytes > available {
            return ReserveOutcome::Infeasible {
                device: self.device,
                requested_bytes: quote.peak_vram_bytes,
                available_bytes: available,
                capacity_bytes: st.capacity_bytes,
            };
        }
        st.reserved_bytes += quote.peak_vram_bytes;
        ReserveOutcome::Reserved(VramReservation {
            ledger: Arc::clone(self),
            reserved_bytes: quote.peak_vram_bytes,
            released: false,
        })
    }
}

/// Outcome of all-or-nothing multi-GPU reservation across heterogeneous devices.
#[derive(Debug)]
pub enum MultiDeviceReserveOutcome {
    Reserved(Vec<VramReservation>),
    Stale {
        device: DeviceId,
        quote_generation: u64,
        current_generation: u64,
    },
    Infeasible {
        device: DeviceId,
        requested_bytes: u64,
        available_bytes: u64,
        capacity_bytes: u64,
    },
}

/// Atomically reserve VRAM across all participating ranks (`P = 2..8`).
/// If ANY device is `Stale` or `Infeasible`, all earlier reservations are dropped
/// immediately (zero leaked VRAM).
pub fn reserve_multi_device_step(
    requests: &[(&Arc<VramLedger>, &StepQuote)],
) -> MultiDeviceReserveOutcome {
    let mut granted: Vec<VramReservation> = Vec::with_capacity(requests.len());
    for &(ledger, quote) in requests {
        match ledger.reserve_step_vram(quote) {
            ReserveOutcome::Reserved(res) => granted.push(res),
            ReserveOutcome::Stale {
                device,
                quote_generation,
                current_generation,
            } => {
                drop(granted);
                return MultiDeviceReserveOutcome::Stale {
                    device,
                    quote_generation,
                    current_generation,
                };
            }
            ReserveOutcome::Infeasible {
                device,
                requested_bytes,
                available_bytes,
                capacity_bytes,
            } => {
                drop(granted);
                return MultiDeviceReserveOutcome::Infeasible {
                    device,
                    requested_bytes,
                    available_bytes,
                    capacity_bytes,
                };
            }
        }
    }
    MultiDeviceReserveOutcome::Reserved(granted)
}
