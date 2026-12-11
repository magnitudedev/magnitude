//! One-shot planned resident import with an owned source and destination.

use crate::{
    ImportArtifactTensor, ImportWorkspaceLease, InvariantError, PoolClass, ResourceDomainId,
    WeightPlan, WeightStorageIdentity,
};
use seismic::Tensor;

/// A persistent destination allocated once from an admitted weight plan.
/// Dropping it before residency publication releases the uncommitted memory.
pub struct ResidentWeightSlot {
    identity: WeightStorageIdentity,
    tensor: Tensor,
    /// The weight's packing bound, which its import makes
    /// (`WeightPlan::bound`): `[bound] f32`, where its plan has one.
    bound: Option<Tensor>,
}

impl ResidentWeightSlot {
    pub fn new(plan: &WeightPlan, charges: &seismic::Charges, tensor: Tensor) -> Result<Self, InvariantError> {
        let device = &charges.device();
        let invariant = |detail: String| InvariantError {
            context: "resident weight slot",
            detail,
        };
        if !tensor.belongs_to(device)
            || tensor.element() != plan.resident
            || tensor.extents() != plan.shape
            || tensor.byte_len() != plan.resident_bytes
        {
            return Err(invariant(format!(
                "{} ({:?}): planned element {:?}, shape {:?}, bytes {}; actual element {:?}, shape {:?}, bytes {}, same device {}",
                plan.descriptor.name,
                plan.role,
                plan.resident,
                plan.shape,
                plan.resident_bytes,
                tensor.element(),
                tensor.extents(),
                tensor.byte_len(),
                tensor.belongs_to(device),
            )));
        }
        let bound = (plan.bound != 0)
            .then(|| Tensor::zeros(charges, seismic::Element::f32(), &[plan.bound]))
            .transpose()
            .map_err(|error| invariant(error.to_string()))?;
        Ok(Self {
            identity: plan.storage_identity(),
            tensor,
            bound,
        })
    }

    pub fn identity(&self) -> &WeightStorageIdentity {
        &self.identity
    }
    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }
    /// The resident weight and its packing bound, which an import writes.
    pub fn parts_mut(&mut self) -> (&Tensor, Option<&mut Tensor>) {
        (&self.tensor, self.bound.as_mut())
    }
    /// The resident weight and its packing bound.
    pub fn into_parts(self) -> (Tensor, Option<Tensor>) {
        (self.tensor, self.bound)
    }
}

pub struct ImportLaunchInputs {
    plan: WeightPlan,
    source: ImportArtifactTensor,
    workspace: ImportWorkspaceLease,
    destination: ResidentWeightSlot,
}

impl ImportLaunchInputs {
    pub fn new(
        plan: WeightPlan,
        source: ImportArtifactTensor,
        workspace: ImportWorkspaceLease,
        destination: ResidentWeightSlot,
    ) -> Self {
        Self {
            plan,
            source,
            workspace,
            destination,
        }
    }
}

pub struct ValidatedImportLaunch {
    core: ImportLaunchCore,
    workspace: ImportWorkspaceLease,
    destination: ResidentWeightSlot,
}

impl ValidatedImportLaunch {
    pub fn new(
        inputs: ImportLaunchInputs,
        domain: &ResourceDomainId,
    ) -> Result<Self, (ImportLaunchInputs, InvariantError)> {
        let source_tensor = inputs.workspace.source();
        let source_matches = source_tensor.element() == inputs.plan.upload
            && crate::resources::source_extents(&inputs.plan).is_ok_and(|extents| source_tensor.extents() == extents)
            && source_tensor.byte_len() == inputs.plan.source_bytes
            && source_tensor.belongs_to(&inputs.destination.tensor().device());
        // A transformed weight uploads the transformed bytes of the stored
        // tensor: the plan holds their logical shape and byte count.
        let stored = inputs.source.stored();
        let transformed = inputs.plan.host_prepared();
        let sliced = !inputs.plan.slice.is_full();
        let valid = inputs.source.artifact() == inputs.plan.component.identity
            && inputs
                .plan
                .descriptor
                .transformed_shape(stored.shape())
                .is_ok_and(|shape| {
                    if sliced {
                        inputs
                            .plan
                            .slice
                            .sliced_shape(&shape)
                            .is_ok_and(|s| s == inputs.plan.shape)
                    } else {
                        shape == inputs.plan.shape
                    }
                })
            && stored.source_element() == Some(inputs.plan.source)
            && (transformed || sliced || stored.source_bytes() == inputs.plan.source_bytes)
            && inputs.destination.identity() == &inputs.plan.storage_identity()
            && inputs.workspace.domain() == domain
            && inputs.workspace.class()
                == (PoolClass::Import {
                    bytes: inputs.plan.source_bytes,
                })
            && inputs.workspace.bytes() == inputs.plan.source_bytes
            && source_matches;
        if !valid {
            return Err((
                inputs,
                InvariantError {
                    context: "import launch",
                    detail: "source, destination, or upload lease differs from admitted weight"
                        .into(),
                },
            ));
        }
        let ImportLaunchInputs {
            plan,
            source,
            workspace,
            destination,
        } = inputs;
        Ok(Self {
            core: ImportLaunchCore {
                plan,
                source,
                domain: domain.clone(),
            },
            workspace,
            destination,
        })
    }

    pub fn domain(&self) -> &ResourceDomainId {
        &self.core.domain
    }
    pub fn class(&self) -> PoolClass {
        PoolClass::Import {
            bytes: self.core.plan.source_bytes,
        }
    }
    pub(crate) fn staged_bytes(&self) -> u64 {
        self.workspace.staged_bytes()
    }
    pub(crate) fn submission_parts_mut(
        &mut self,
    ) -> (
        &ImportLaunchCore,
        &mut ImportWorkspaceLease,
        &mut ResidentWeightSlot,
    ) {
        (&self.core, &mut self.workspace, &mut self.destination)
    }
    pub(crate) fn into_submission_parts(
        self,
    ) -> (ImportLaunchCore, ImportWorkspaceLease, ResidentWeightSlot) {
        (self.core, self.workspace, self.destination)
    }
}

pub struct ImportLaunchCore {
    plan: WeightPlan,
    source: ImportArtifactTensor,
    domain: ResourceDomainId,
}

impl ImportLaunchCore {
    pub fn plan(&self) -> &WeightPlan {
        &self.plan
    }
    pub fn source(&self) -> &ImportArtifactTensor {
        &self.source
    }
    pub fn into_parts(self) -> (WeightPlan, ImportArtifactTensor) {
        (self.plan, self.source)
    }
}
