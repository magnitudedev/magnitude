//! Bind public devices and tensors to one selected step.

use std::collections::HashMap;
use crate::kernel::{
    CompilationError, CompiledKernel, ComposedStepGraph, DirectEntry, DispatchEncoder,
    FormedCompiledKernel, FormedRegionCompileCache, KernelEntry, RegionEntrySourceSpec, RowRegime,
    ScratchSlotId, ScratchSlotSpec, StepGraphError, StepNodeAction, StepNodeId,
};
use crate::{Device, DevicePhysics, DeviceSpec, PrecisionContract, Tensor};
use seismic_runtime::execution::{offer, step_graph::builder};
use super::{FusedStepPlan, RegionValueId};

/// An opened device by default, or a cold inspection target. Only an opened
/// group's agreed projection can authorize exchanges for production.
#[derive(Default, Clone, Copy)]
pub struct ComposedSearchContext<'a>(builder::ComposedSearchContext<'a>);

impl<'a> ComposedSearchContext<'a> {
    pub fn inspection(target: &'a DevicePhysics) -> Self {
        Self(builder::ComposedSearchContext {
            history_tokens: None,
            scan_visits: None,
            inspection_target: Some(builder::InspectionTarget::Optimize(target)),
            collective_links: None,
        })
    }

    /// Inspect the canonical qualification body without creating a runnable
    /// kernel or registering a device qualification.
    pub fn qualification_inspection(target: &'a DeviceSpec) -> Self {
        Self(builder::ComposedSearchContext {
            inspection_target: Some(builder::InspectionTarget::Qualify(target)),
            ..Default::default()
        })
    }

    /// Observed KV traversals indexed by the original step-node position.
    pub fn with_history_tokens(mut self, tokens: &'a std::collections::BTreeMap<usize, seismic_runtime::api::measure::pricing::ObservedHistory>) -> Self {
        self.0.history_tokens = Some(tokens);
        self
    }

    /// Observed per-segment recurrent scan visits indexed by the original step-node position,
    /// strictly type-distinct from attention KV depths (`ObservedHistory`).
    pub fn with_scan_visits(
        mut self,
        visits: &'a std::collections::BTreeMap<usize, seismic_runtime::api::measure::pricing::RecurrentScanVisits>,
    ) -> Self {
        self.0.scan_visits = Some(visits);
        self
    }

    pub fn with_exchanges(mut self, exchanges: &'a crate::group::ExchangeProjection) -> Self {
        self.0.collective_links = Some(builder::CollectivePlacement::Opened(exchanges.exchanges()));
        self
    }
}

/// Warm only local programs. A group must still agree on its exchanges and
/// select an executable before issue.
pub fn warm_regions(
    device: &Device,
    entries: &[RegionEntrySourceSpec],
    regime: RowRegime,
    batch_m: u32,
    precision: &PrecisionContract,
    cache: &mut FormedRegionCompileCache,
    graph: &ComposedStepGraph,
) -> Result<(), CompilationError> {
    builder::build_formed_regions_for_device_with_context(
        device.inner(), entries, regime, batch_m, precision, Default::default(), cache, Some(graph),
    ).map(|_| ())
}

/// Resolve logical operators and their wires on the supplied device.
#[allow(clippy::too_many_arguments)]
pub fn fuse_step_graph_with_regions(
    device: &Device,
    graph: &ComposedStepGraph,
    scratch: &[ScratchSlotSpec],
    entries: &[RegionEntrySourceSpec],
    wires: &HashMap<RegionValueId, ScratchSlotId>,
    regime: RowRegime,
    batch_m: u32,
    precision: &PrecisionContract,
    context: ComposedSearchContext<'_>,
    cache: &mut FormedRegionCompileCache,
) -> Result<FusedStepPlan, StepGraphError> {
    offer::fuse_step_graph_with_regions(
        device.inner(), graph, scratch, entries, wires, regime, batch_m, precision, context.0, cache,
    )
}

/// Type-safe action binder for a compiled step execution pass.
///
/// Binds typed [`CompiledKernel<E>`] + `E::Args` (converting via `E::bind_args` into
/// runtime `DispatchArgs`) as well as non-kernel transfer, collective, and
/// control actions.
#[derive(Default)]
pub struct NodeActions<'a> {
    actions: HashMap<StepNodeId, StepNodeAction<'a>>,
}

impl<'a> NodeActions<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind a prepared [`CompiledKernel<E>`] with its typed `args` and `outputs` to `node`.
    pub fn bind_kernel<E: DirectEntry>(
        &mut self,
        node: StepNodeId,
        kernel: &CompiledKernel<E>,
        args: &'a E::Args<'_>,
        outputs: &'a E::OutputArgs<'_>,
        indirect_count_tensor: Option<&'a Tensor>,
    ) -> Result<&mut Self, StepGraphError> {
        let (_, formed, encoded) = kernel
            .encode(args, Some(outputs), &[])
            .map_err(|err| StepGraphError::DispatchFailed(format!("node {node:?}: {err}")))?;
        Ok(self.bind_selected(node, formed, encoded, indirect_count_tensor))
    }

    /// Select before inserting the action, so a failed bind cannot publish a partial invocation.
    pub fn bind_encoded<E: KernelEntry>(
        &mut self,
        node: StepNodeId,
        kernel: &CompiledKernel<E>,
        encoded: DispatchEncoder<'a>,
        indirect_count_tensor: Option<&'a Tensor>,
    ) -> Result<&mut Self, StepGraphError> {
        let formed = kernel.bind_encoded(&encoded)
            .map_err(|err| StepGraphError::DispatchFailed(format!("node {node:?}: {err}")))?;
        Ok(self.bind_selected(node, formed, encoded, indirect_count_tensor))
    }

    /// Retain the exact selection even if the catalog drops or replaces its entry.
    pub fn bind_selected(
        &mut self,
        node: StepNodeId,
        formed: std::sync::Arc<FormedCompiledKernel>,
        encoded: DispatchEncoder<'a>,
        indirect_count_tensor: Option<&'a Tensor>,
    ) -> &mut Self {
        self.actions.insert(node, super::selected_action(formed, encoded, indirect_count_tensor));
        self
    }

    /// Bind a formed kernel with pre-encoded [`DispatchEncoder`] to `node`.
    pub fn bind_formed_encoded(
        &mut self,
        node: StepNodeId,
        formed: &'a FormedCompiledKernel,
        encoded: DispatchEncoder<'a>,
        indirect_count_tensor: Option<&'a Tensor>,
    ) -> &mut Self {
        self.actions.insert(
            node,
            super::action(formed, encoded, indirect_count_tensor),
        );
        self
    }

    /// Bind a non-kernel tensor copy action to `node`.
    pub fn bind_tensor_copy(
        &mut self,
        node: StepNodeId,
        src: &'a Tensor,
        dst: &'a Tensor,
    ) -> &mut Self {
        self.actions.insert(
            node,
            StepNodeAction::TensorCopy {
                src: src.inner(),
                dst: dst.inner(),
            },
        );
        self
    }

    /// Bind a collective copy action to `node`.
    pub fn bind_collective_copy(
        &mut self,
        node: StepNodeId,
        src: Option<&'a Tensor>,
        dst: Option<&'a Tensor>,
    ) -> &mut Self {
        self.actions.insert(
            node,
            StepNodeAction::CollectiveCopy {
                src: src.map(Tensor::inner),
                dst: dst.map(Tensor::inner),
            },
        );
        self
    }

    /// Bind an event wait or record to its role-specific timeline and value.
    pub fn bind_timeline(&mut self, node: StepNodeId, op: crate::timeline::TimelineOperation) -> &mut Self {
        self.actions.insert(node, StepNodeAction::Timeline(op));
        self
    }

    /// Bind a lease transition or local barrier to `node`.
    pub fn bind_control_op(&mut self, node: StepNodeId) -> &mut Self {
        self.actions.insert(node, StepNodeAction::ControlOp);
        self
    }

    pub fn into_inner(self) -> HashMap<StepNodeId, StepNodeAction<'a>> {
        self.actions
    }
}
