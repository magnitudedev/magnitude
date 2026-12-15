//! Model-side geometry and replay for Seismic's composed steps.

use std::collections::HashMap;
use std::sync::Arc;
use seismic::kernel::{
    BindingGenerations, CompiledStepPlan, ComposedStepGraph, GraphCompatDigest, RevalidatedStepRun,
    StepCancellationToken, StepExecutionReceipt, StepGraphError, StepNodeId, ValidatedIndexCache,
};
use seismic::{Device, Element};
use seismic::step::ViewGeometryKey;
pub use seismic::step::{
    FusedStepPlan, KernelNodeSpec, NodeActions, StepGraphComposer, fuse_step_graph_with_regions,
};

/// Helper to build a dense row-major [`ViewGeometryKey`] for a scratch slot or
/// external write tensor.
pub fn dense_geometry_key(
    allocation_id: u64,
    element: Element,
    shape: &[usize],
) -> ViewGeometryKey {
    let shape_u64: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    let byte_len = element
        .canonical_byte_len(&shape_u64)
        .expect("dense_geometry_key shape must have valid canonical byte length");
    let mut strides = vec![1isize; shape.len()];
    let mut acc = 1isize;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(shape[i] as isize);
    }
    ViewGeometryKey {
        allocation_id,
        slab_lease: None,
        byte_offset: 0,
        byte_len,
        repr: element.id(),
        shape: shape.to_vec(),
        strides,
    }
}

/// Reusable compiled Seismic step program bound to one [`Device`] and one
/// [`ComposedStepGraph`] [`GraphCompatDigest`].
///
/// Owns the [`CompiledStepPlan`] and executes repeated steps with updated
/// [`BindingGenerations`] via `rebind_and_revalidate` + `execute_revalidated`
/// (with `CapturedReplay` / `UncapturedFallback` and `StepCancellationToken`).
pub struct StepProgram {
    device: Device,
    plan: CompiledStepPlan,
}

impl StepProgram {
    /// Compile the graph on the device that owns its scratch allocations.
    pub fn compile(
        graph: ComposedStepGraph,
        charges: &seismic::Charges,
    ) -> Result<Self, StepGraphError> {
        let device = charges.device();
        let plan = seismic::step::compile(graph, charges)?;
        Ok(Self { device, plan })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn graph(&self) -> &ComposedStepGraph {
        self.plan.graph()
    }

    pub fn graph_compat_digest(&self) -> GraphCompatDigest {
        self.plan.graph_compat_digest()
    }

    pub fn index_cache(&self) -> &Arc<ValidatedIndexCache> {
        self.plan.index_cache()
    }

    pub fn replay_count(&self) -> u64 {
        self.plan.replay_count()
    }

    pub fn active_generations(&self) -> Option<&BindingGenerations> {
        self.plan.active_generations()
    }

    pub fn is_capture_eligible(&self) -> bool {
        self.plan.is_capture_eligible()
    }

    /// Snapshot current mutable [`BindingGenerations`] from the compiled graph
    /// and device-scoped [`ValidatedIndexCache`].
    pub fn snapshot_generations(&self, step_generation: u64) -> BindingGenerations {
        BindingGenerations::from_graph(self.plan.graph(), self.plan.index_cache(), step_generation)
    }

    /// Rebind mutable [`BindingGenerations`], verify [`GraphCompatDigest`] against
    /// `candidate_graph` (if supplied), and revalidate all `BufferCert`s /
    /// `ExecutionHazardPin`s.
    pub fn rebind_and_revalidate(
        &mut self,
        candidate_graph: Option<&ComposedStepGraph>,
        new_bindings: BindingGenerations,
        failed_producers: &HashMap<StepNodeId, String>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<RevalidatedStepRun, StepGraphError> {
        self.plan.rebind_and_revalidate(
            candidate_graph,
            new_bindings,
            failed_producers,
            cancel,
        )
    }

    /// Execute a [`RevalidatedStepRun`] with typed [`NodeActions`], releasing
    /// all execution hazard pins on completion, error, or cancellation.
    pub fn execute_revalidated(
        &mut self,
        run: RevalidatedStepRun,
        actions: NodeActions<'_>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepExecutionReceipt, StepGraphError> {
        self.plan
            .execute_revalidated(run, actions.into_inner(), cancel)
    }

    /// Convenience helper combining [`Self::rebind_and_revalidate`] and
    /// [`Self::execute_revalidated`].
    pub fn execute(
        &mut self,
        candidate_graph: Option<&ComposedStepGraph>,
        new_bindings: BindingGenerations,
        failed_producers: &HashMap<StepNodeId, String>,
        actions: NodeActions<'_>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepExecutionReceipt, StepGraphError> {
        let run = self.rebind_and_revalidate(
            candidate_graph,
            new_bindings,
            failed_producers,
            cancel,
        )?;
        self.execute_revalidated(run, actions, cancel)
    }
}
