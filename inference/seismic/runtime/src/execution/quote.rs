//! Pure analytical `StepQuote` (`runtime::execution::quote`).
//!
//! # Design contract
//! - **100% pure analytical** from measured [`DevicePhysics`] + finalized
//!   [`ComposedStepGraph`] + optional [`LinkCurve`].
//! - **ZERO live-serving feedback loops**, zero moving averages, zero telemetry
//!   feedback state, and **zero admission / ledger state** — deterministic,
//!   side-effect-free, and completes in `< 5 ms` (typically tens of microseconds).
//! - All physical memory accounting and admission live exclusively in the
//!   embedder's `Ledgers` / `Charges` (`seismic_memory::Store` / `Entry`).

use std::collections::{BTreeSet, HashMap};

use seismic_lang::program::DeviceId;
use seismic_schedule::planner::{
    project_resource_services, MissingServiceRates, ResourceServiceDemand,
};
use seismic_schedule::planning::collective::LinkCurve;
use seismic_topology::StoreIdentity;

use seismic_operand::DevicePhysics;

use super::layout::{BackingId, BackingLifetime, BackingRequirement, MemoryLayout};
use super::step_graph::{ComposedStepGraph, StepNodeId, StepNodeKind};

/// Errors returned while computing a pure analytical [`StepQuote`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepQuoteError {
    InvalidHardwareProfile(String),
    VramOverflow,
    CollectiveCostError(String),
}

/// Pure analytical memory-demand and latency quote for one device's execution
/// of a step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepQuote {
    pub device: DeviceId,
    /// Resident model weights / static buffers on this device.
    pub resident_weight_bytes: u64,
    /// KV / slab / recurrent state bytes live on this device for this step.
    pub kv_slab_bytes: u64,
    /// Exact peak aliased scratch arena bytes from [`MemoryLayout::workspace_bytes`].
    pub scratch_bytes: u64,
    /// Non-aliased step activation / I/O bytes.
    pub activation_bytes: u64,
    /// Exact total peak VRAM bytes (`resident + kv_slab + scratch + activation`).
    pub peak_vram_bytes: u64,
    /// Authoritative [`MemoryLayout`] consumed by this quote.
    pub layout: MemoryLayout,
    /// Missing measurements prevent a latency prediction, never a footprint.
    pub predicted_latency_us: Result<f64, MissingServiceRates>,
    /// Number of tokens processed by this step.
    pub total_tokens: u32,
}

impl StepQuote {
    pub fn predicted_tok_per_s(&self) -> Result<f64, MissingServiceRates> {
        let elapsed = self.predicted_latency_us?;
        if !elapsed.is_finite() || elapsed <= 0.0 {
            return Err(MissingServiceRates::ELAPSED);
        }
        Ok(f64::from(self.total_tokens) * 1e6 / elapsed)
    }

    /// Compute a pure analytical [`StepQuote`] for `device` from its opened
    /// [`DevicePhysics`], finalized [`ComposedStepGraph`], static memory
    /// footprints, and optional multi-GPU [`LinkCurve`].
    ///
    /// Populates a single authoritative [`MemoryLayout`] with all memory
    /// backings (resident weights, KV slab, activations, and aliased workspace)
    /// and delegates to [`Self::analyze_layout`] so `MemoryLayout` owns all
    /// memory totals while traffic/latency remain separate.
    #[allow(clippy::too_many_arguments)]
    pub fn analyze(
        device: DeviceId,
        physics: &DevicePhysics,
        graph: &ComposedStepGraph,
        resident_weight_bytes: u64,
        kv_slab_bytes: u64,
        activation_bytes: u64,
        total_tokens: u32,
        link_curve: Option<&LinkCurve>,
    ) -> Result<Self, StepQuoteError> {
        // Guard against u64 overflow across all static + workspace terms.
        let _ = resident_weight_bytes
            .checked_add(kv_slab_bytes)
            .and_then(|v| v.checked_add(graph.scratch_arena_bytes()))
            .and_then(|v| v.checked_add(activation_bytes))
            .ok_or(StepQuoteError::VramOverflow)?;

        let store = StoreIdentity::HostRam;
        let mut layout =
            MemoryLayout::analytical_for_graph(store.clone(), graph, 0, BTreeSet::new());
        if resident_weight_bytes > 0 {
            layout.add_backing(BackingRequirement {
                id: BackingId::RetainedClass(1),
                store: store.clone(),
                peak_bytes: resident_weight_bytes,
                residual_bytes: 0,
                largest_allocation_bytes: resident_weight_bytes,
                lifetime: BackingLifetime::Retained,
                constraints: BTreeSet::new(),
            });
        }
        if kv_slab_bytes > 0 {
            layout.add_backing(BackingRequirement {
                id: BackingId::RetainedClass(2),
                store: store.clone(),
                peak_bytes: kv_slab_bytes,
                residual_bytes: 0,
                largest_allocation_bytes: kv_slab_bytes,
                lifetime: BackingLifetime::Retained,
                constraints: BTreeSet::new(),
            });
        }
        if activation_bytes > 0 {
            layout.add_backing(BackingRequirement {
                id: BackingId::CallerTensor(1),
                store,
                peak_bytes: activation_bytes,
                residual_bytes: 0,
                largest_allocation_bytes: activation_bytes,
                lifetime: BackingLifetime::StepTransient,
                constraints: BTreeSet::new(),
            });
        }
        let mut quote = Self::analyze_layout(
            device,
            physics,
            graph,
            &layout,
            total_tokens,
            link_curve,
        )?;
        quote.resident_weight_bytes = resident_weight_bytes;
        quote.kv_slab_bytes = kv_slab_bytes;
        quote.activation_bytes = activation_bytes;
        Ok(quote)
    }

    /// Compute a pure analytical [`StepQuote`] where the per-store
    /// [`MemoryLayout`] projection owns ALL memory totals (`peak_vram_bytes`
    /// and `scratch_bytes`), while traffic and critical-path latency are
    /// derived purely from `physics`, `graph`, and `link_curve`.
    pub fn analyze_layout(
        device: DeviceId,
        physics: &DevicePhysics,
        graph: &ComposedStepGraph,
        layout: &MemoryLayout,
        total_tokens: u32,
        link_curve: Option<&LinkCurve>,
    ) -> Result<Self, StepQuoteError> {
        let scratch_bytes = layout.workspace_bytes();
        let peak_vram_bytes = layout.total_peak_bytes();
        let resident_weight_bytes = layout
            .backings()
            .values()
            .filter(|r| matches!(r.id, BackingId::RetainedClass(1)))
            .map(|r| r.peak_bytes)
            .sum();
        let kv_slab_bytes = layout
            .backings()
            .values()
            .filter(|r| matches!(r.id, BackingId::RetainedClass(2)))
            .map(|r| r.peak_bytes)
            .sum();
        let activation_bytes = layout
            .backings()
            .values()
            .filter(|r| matches!(r.id, BackingId::CallerTensor(_)))
            .map(|r| r.peak_bytes)
            .sum();

        let mut missing = MissingServiceRates::default();
        let price = |demand: ResourceServiceDemand, missing: &mut MissingServiceRates| {
            let (cost, load) = project_resource_services(&demand, physics)
                .map_err(StepQuoteError::InvalidHardwareProfile)?;
            *missing |= load.missing;
            Ok::<_, StepQuoteError>(cost.total_us)
        };

        // Critical-path analytical DAG latency over nodes belonging to `device`.
        let mut finish_us: HashMap<StepNodeId, f64> = HashMap::with_capacity(graph.nodes().len());
        let mut critical_path_us: f64 = 0.0;
        let graph_captured = graph.is_graph_captured();

        for &nid in graph.topo_order() {
            let node = graph.node(nid).expect("topo_order node exists");
            if node.device != device {
                continue;
            }
            // Capture changes the submission boundary even on a graph of
            // collective nodes alone. A direct launch does not measure replay.
            if graph_captured {
                missing |= MissingServiceRates::LAUNCH;
            }
            // This projection has no release times for other ranks. A local
            // predecessor without a finish has already recorded its own gap.
            let mut pred_done = 0.0f64;
            for &pred in &node.predecessors {
                if graph.node(pred).expect("verified predecessor").device != device {
                    missing |= MissingServiceRates::REMOTE_RELEASE;
                } else if missing.is_empty() {
                    pred_done = pred_done.max(finish_us[&pred]);
                }
            }

            let node_us = match &node.kind {
                StepNodeKind::KernelLaunch { .. } => {
                    let demand = node
                        .workload
                        .to_resource_service_demand(if graph_captured { 0 } else { 1 });
                    price(demand, &mut missing)?
                }
                StepNodeKind::Collective {
                    realization,
                    op,
                    ranks,
                    payload_bytes,
                    exact_floor,
                    ..
                } => {
                    let Some(route) = realization else {
                        // A single-rank copy still needs a physical movement
                        // witness. A curve alone cannot select a protocol.
                        missing |= match ranks.as_slice() {
                            [] => return Err(StepQuoteError::CollectiveCostError(
                                "collective has no participants".into(),
                            )),
                            [_] => MissingServiceRates::TRANSFER,
                            _ => MissingServiceRates::LINK,
                        };
                        continue;
                    };
                    route.check(*op, ranks, *payload_bytes, *exact_floor)
                        .map_err(StepQuoteError::CollectiveCostError)?;
                    if link_curve.is_some_and(|c| c != &route.target().calibration().curve) {
                        return Err(StepQuoteError::CollectiveCostError(
                            "quote uses a different collective calibration".into(),
                        ));
                    }
                    route.estimated_us()
                }
                StepNodeKind::Transfer { .. } => {
                    // A device read stream cannot price a directed copy.
                    missing |= MissingServiceRates::TRANSFER;
                    continue;
                }
                StepNodeKind::LeaseOp { .. } | StepNodeKind::EventFence { .. } => {
                    missing |= MissingServiceRates::CONTROL;
                    continue;
                }
            };

            // Continue collecting gaps without propagating partial times.
            if !missing.is_empty() {
                continue;
            }
            let end_us = pred_done + node_us;
            finish_us.insert(nid, end_us);
            if end_us > critical_path_us {
                critical_path_us = end_us;
            }
        }

        Ok(StepQuote {
            device,
            resident_weight_bytes,
            kv_slab_bytes,
            scratch_bytes,
            activation_bytes,
            peak_vram_bytes,
            layout: layout.clone(),
            predicted_latency_us: if missing.is_empty() { Ok(critical_path_us) } else { Err(missing) },
            total_tokens,
        })
    }
}
