//! Observe the opening and implementation used for decoder reload checks.

use crate::kernel::{FormedCompiledKernel, StepNodeId};
use crate::Device;

/// Identity of a live tensor view, including rank-zero and empty views.
/// A weak pin prevents address reuse without retaining the allocation.
#[derive(Clone, Debug)]
pub struct TensorIdentity(std::sync::Weak<seismic_runtime::api::tensor::TensorInner>);

impl TensorIdentity {
    pub fn of(tensor: &crate::Tensor) -> Self {
        Self(std::sync::Arc::downgrade(tensor.inner()))
    }

    #[inline]
    pub fn matches(&self, tensor: &crate::Tensor) -> bool {
        self.0.as_ptr() == std::sync::Arc::as_ptr(tensor.inner())
    }
}

impl PartialEq for TensorIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

impl Eq for TensorIdentity {}

/// A reload cannot move resident state between two openings of one device.
pub fn owns_selection(device: &Device, selection: &super::FusedStepPlan) -> bool {
    selection.graph().producer_for(device.inner().device_id()).is_ok()
}

/// Identify the exact selected implementation for a single-kernel observation.
pub fn kernel_code_digest(kernel: &FormedCompiledKernel) -> [u8; 32] {
    seismic_runtime::execution::step_graph::KernelLaunchCompatSpec::from_formed(
        StepNodeId(0),
        kernel,
        None,
    )
    .code_digest
}

/// Exercise cache identity on a live opening without constructing a step graph.
#[cfg(feature = "fixtures")]
pub fn build_regions(
    device: &Device,
    entries: &[crate::kernel::RegionEntrySourceSpec],
    regime: crate::kernel::RowRegime,
    batch_m: u32,
    precision: &crate::PrecisionContract,
    cache: &mut crate::kernel::FormedRegionCompileCache,
) -> Result<crate::kernel::FormedRegionStepPlan, crate::kernel::CompilationError> {
    seismic_runtime::execution::build_formed_regions_for_device(
        device.inner(),
        entries,
        regime,
        batch_m,
        precision,
        cache,
    )
}

/// Exercise graph-owned scratch under the same opening and scoped grant.
#[cfg(feature = "fixtures")]
pub fn compile_arena_backed(
    graph: crate::kernel::ComposedStepGraph,
    charges: &crate::Charges,
) -> Result<crate::kernel::CompiledStepPlan, crate::kernel::StepGraphError> {
    let producer = graph.producer_for(charges.inner().device().device_id())?;
    Ok(crate::kernel::CompiledStepPlan::compile_arena_backed(
        graph,
        std::sync::Arc::clone(charges.inner().device()),
        producer,
        charges.inner().clone(),
    ))
}

/// Mirror a host-validated table read in a CUDA graph. The owner still
/// retires the read on completion and abandons it on pre-issue failure.
pub fn capture_table_read(
    run: &mut crate::kernel::RevalidatedStepRun,
    gate: &crate::Timeline<crate::timeline::Gate>,
    read: &crate::Timeline<crate::timeline::Reached>,
    value: u64,
) {
    run.capture_table_read(&gate.host, &read.host, value);
}
