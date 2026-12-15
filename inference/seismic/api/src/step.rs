//! Logical region inputs and bound step invocations. A binding borrows the
//! actual storage for the lifetime of the action. Preparation and issue use
//! the runtime's selected artifact and hold its resources through completion.

pub mod assessment;
pub mod decoder;
mod native;

use crate::kernel::{
    CompiledStepPlan, ComposedStepGraph, DispatchEncoder, DispatchError, FormedCompiledKernel,
    PendingDispatch, StepNodeAction,
};
use crate::{Charges, Device, Tensor};
use std::sync::Arc;

pub use crate::kernel::{tensor_geometry, MemoryScope, RankId, StepExecutionMode, StepGraphError};
pub use native::{ComposedSearchContext, NodeActions, fuse_step_graph_with_regions, warm_regions};
pub use seismic_runtime::execution::{
    BindingCompatibilityKey, CandidateGeneration, CandidateId, ExternalPortAbi, FamilyId,
    GenerationError, GenerationId, GenerationPin, GenerationRegistry, PinnedStepCompletion,
    PortAccess, PublishReceipt, SlabLeaseId, StateRegionContract, StateRole, ViewGeometryKey,
    WriteCoverageProof, state_semantics_digest,
};
pub use seismic_runtime::execution::offer::{
    EntryResourceEstimate, FusedStepPlan, KernelNodeSpec, OpBarrierFlags, ParallelDomainSummary,
    PartitionCutReason, RegionValueId, StepGraphComposer,
};
pub use seismic_runtime::execution::step_graph::{
    CollectiveEffectDispatcher, CollectivePrecisionPolicy, DirectedCollectiveBinding,
    DirectedRankEndpoint,
};

/// Bind one rank's directed views. A send and a receive need different
/// endpoint sets, so absence must survive binding until collective admission.
pub fn directed_endpoint<'a>(
    rank: RankId,
    src: Option<&'a Tensor>,
    dst: Option<&'a Tensor>,
) -> DirectedRankEndpoint<'a> {
    DirectedRankEndpoint {
        rank,
        src: src.map(Tensor::inner),
        dst: dst.map(Tensor::inner),
    }
}

/// Move the encoded arguments into a deferred invocation. An indirect count
/// remains a device view until the runtime resolves the launch.
pub fn action<'a>(
    formed: &'a FormedCompiledKernel,
    arguments: DispatchEncoder<'a>,
    indirect_count: Option<&'a Tensor>,
) -> StepNodeAction<'a> {
    StepNodeAction::FormedKernel {
        formed,
        args: arguments.into_runtime(),
        indirect_count_tensor: indirect_count.map(Tensor::inner),
    }
}

/// Bind a selected specialization whose lifetime belongs to the invocation.
pub fn selected_action<'a>(
    formed: Arc<FormedCompiledKernel>,
    arguments: DispatchEncoder<'a>,
    indirect_count: Option<&'a Tensor>,
) -> StepNodeAction<'a> {
    StepNodeAction::SelectedKernel {
        formed,
        args: arguments.into_runtime(),
        indirect_count_tensor: indirect_count.map(Tensor::inner),
    }
}

/// Submit an already encoded individual invocation. The runtime validates
/// tensor ownership, sizes and certificates before transferring to the queue.
pub fn enqueue(
    device: &Device,
    formed: &Arc<FormedCompiledKernel>,
    arguments: DispatchEncoder<'_>,
) -> Result<PendingDispatch, DispatchError> {
    seismic_runtime::execution::dispatch::enqueue_selected(
        device.inner(), Arc::clone(formed), arguments.as_runtime(), None,
    ).map(PendingDispatch)
}

/// Compile the graph on the opening which owns its grant. A cloned
/// selection retains both its producer identity and its opening.
pub fn compile(
    graph: ComposedStepGraph,
    charges: &Charges,
) -> Result<CompiledStepPlan, StepGraphError> {
    let charges = charges.inner();
    let producer = graph.producer_for(charges.device().device_id())?;
    Ok(CompiledStepPlan::compile(
        graph,
        Arc::clone(charges.device()),
        producer,
        charges.clone(),
    ))
}
