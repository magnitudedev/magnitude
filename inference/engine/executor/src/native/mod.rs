mod attestation;
pub(crate) mod catalog;
mod import;
mod precision;
mod preparation;
mod qualification;
#[cfg(test)]
pub(crate) use qualification::inspect_probe_bindings;
pub(crate) mod step;
mod tuning;

pub use attestation::{AttestedPrograms, ReloadableComponents};
pub(crate) use catalog::TargetCatalog;
pub(crate) use import::{AttestedImport, ImportKernels};
pub use precision::{NumericalProfile, ResolvedNumericalProfile};
#[cfg(test)]
pub(crate) use preparation::ordinary_steps;
pub(crate) use preparation::{DiagnosticSpecs, target_specializations};
pub(crate) use step::{
    KernelNodeSpec, NodeActions, StepGraphComposer, StepProgram, dense_geometry_key,
};
pub use tuning::{
    FormationReport, MEASUREMENT_ERROR_RATE, MIN_SAMPLE_SECONDS, RoomNow,
    STANDARD_TUNING_BUDGET, TuningContext, TuningEvent, TuningObserver, TuningRoom, TuningSettings,
    TuningWeightSource, UnpreparedUnits, UnreportedTuning, ZeroTuningWeights,
};

use crate::ExecutionPath;
use seismic::BackendName;
use std::fmt;

/// A failure of the native program catalog, reported with the execution
/// path and the backend of the opened device it was preparing for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogError {
    pub path: ExecutionPath,
    pub backend: BackendName,
    pub failure: CatalogFailure,
}

impl CatalogError {
    pub(crate) fn native(backend: BackendName, failure: CatalogFailure) -> Self {
        Self {
            path: ExecutionPath::Native,
            backend,
            failure,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CatalogFailure {
    Preparation {
        entry: &'static str,
        bindings: String,
        outcome: String,
    },
    Qualification {
        entry: &'static str,
        bindings: String,
        outcome: String,
    },
    /// The model's statics or bound elements for an entry lie outside its
    /// kernel's domain on the backend: no configuration of the implementation
    /// executes them.
    KernelDomain {
        entry: &'static str,
        elements: Vec<(String, String)>,
        statics: Vec<(String, u64)>,
    },
}

impl fmt::Display for CatalogError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let path = self.path;
        let backend = self.backend.as_str();
        match &self.failure {
            CatalogFailure::Preparation {
                entry,
                bindings,
                outcome,
            } => write!(
                formatter,
                "failed to prepare {entry} on {path} ({backend}) with {bindings}: {outcome}"
            ),
            CatalogFailure::Qualification {
                entry,
                bindings,
                outcome,
            } => write!(
                formatter,
                "failed to qualify {entry} on {path} ({backend}) with {bindings}: {outcome}"
            ),
            CatalogFailure::KernelDomain {
                entry,
                elements,
                statics,
            } => {
                write!(
                    formatter,
                    "{entry} has no admissible {backend} configuration"
                )?;
                if !elements.is_empty() {
                    formatter.write_str(" for [")?;
                    for (index, (name, repr)) in elements.iter().enumerate() {
                        if index > 0 {
                            formatter.write_str(", ")?;
                        }
                        write!(formatter, "{name}={repr}")?;
                    }
                    formatter.write_str("]")?;
                }
                let statics = statics
                    .iter()
                    .map(|(name, value)| format!("{name}={value}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(formatter, " at {statics}")
            }
        }
    }
}

impl std::error::Error for CatalogError {}

/// State copies and streamed table fills own only their preallocated buffers.
pub(crate) fn require_scratch_free(
    formed: &seismic::kernel::FormedCompiledKernel,
) -> Result<(), crate::SubmitError> {
    let selected = formed.prepared();
    let layout = selected.dispatch_layout();
    if layout.scratch_workspace.is_some() || !layout.dedicated_scratch_buffers.is_empty() {
        return Err(crate::SubmitError::Invariant(crate::InvariantError {
            context: "native scratch admission",
            detail: format!("{} {:?} requires unplanned device scratch",
                selected.entry_name(), selected.bindings().known_dims),
        }));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QualificationCase {
    Import,
    State,
    TargetEmbedding,
    TargetAttention,
    TargetRecurrent,
    TargetStateSpace,
    TargetShortConv,
    TargetDense,
    TargetRouted,
    TargetGeneralRouted,
    Readout,
    Sampling,
    Head,
    Vision,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QualificationReport {
    cases: Vec<QualificationCase>,
    /// Successful independent decoder fixtures, in dispatch order. Each pair
    /// names the input specialization and the actual emitted implementation.
    /// These observations are not evidence for a composed step or other sizes.
    decoder_probes: Vec<(crate::KernelSpecialization, [u8; 32])>,
    storage_probes: Vec<(crate::KernelSpecialization, [u8; 32])>,
    vision_probes: Vec<(crate::KernelSpecialization, [u8; 32])>,
}

impl QualificationReport {
    pub fn cases(&self) -> &[QualificationCase] {
        &self.cases
    }

    pub fn decoder_probes(&self) -> &[(crate::KernelSpecialization, [u8; 32])] {
        &self.decoder_probes
    }

    /// Exact conversion and row-copy witnesses. These describe only the
    /// tested workload on the opening that owns the report.
    pub fn storage_probes(&self) -> &[(crate::KernelSpecialization, [u8; 32])] {
        &self.storage_probes
    }

    /// Individual vision calls exercised by the qualification fixture.
    pub fn vision_probes(&self) -> &[(crate::KernelSpecialization, [u8; 32])] {
        &self.vision_probes
    }

    pub(super) fn clear(&mut self) {
        self.vision_probes = Vec::new();
        self.cases = Vec::new();
        self.storage_probes = Vec::new();
        self.decoder_probes = Vec::new();
    }
}

#[cfg(test)]
mod qualification_tests {
    use super::*;
    use crate::{RecurrentBinding, RecurrentForm, operators::compiled as ops};
    use seismic::Element;

    #[test]
    fn packed_recurrent_prepares_with_the_qwen_4b_binding() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        // Only a host with Metal runs it; a Metal executor it has must open.
        if !crate::test_support::available(&catalog, BackendName::Metal) {
            return;
        }
        let device = crate::test_support::open_backend(&catalog, BackendName::Metal)
            .expect("an available Metal executor opens");
        // Native Metal residents use the rows16 layout.
        let rows16 =
            |representation| Element::stored(representation, seismic::Layout::Rows16).unwrap();
        let q4k = rows16("q4k");
        let q5k = rows16("q5k");
        let q8 = rows16("q8g32s");
        let binding = RecurrentBinding {
            key_heads: 16,
            value_heads: 32,
            grouped: false,
            width: 128,
            convolution_width: 4,
            decay_width: 1,
            key_norm_epsilon: 1.0e-6_f32.to_bits(),
            gate_function: 0,
            norm: Element::bf16(),
            qkv: q5k,
            gate: q4k,
            alpha: q8,
            beta: q8,
            recurrent_norm: Element::bf16(),
            output: q5k,
            activation: Element::bf16(),
            form: RecurrentForm::PerHead,
        };
        let mut catalog = TargetCatalog::new(device).unwrap();
        let precision = catalog.precision().clone();
        catalog
            .prepare_gated_delta_project(&ops::gated_delta_project_spec(
                &binding,
                true,
                precision.clone(),
            ))
            .unwrap();
        catalog
            .prepare_gated_delta(&ops::gated_delta_spec_from_binding(
                &binding,
                precision.clone(),
            ))
            .unwrap();
        catalog
            .prepare_attention_output(&ops::recurrent_output_spec(
                &binding, false, false, precision,
            ))
            .unwrap();
    }
}
