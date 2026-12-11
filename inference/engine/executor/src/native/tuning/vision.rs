#![allow(dead_code, unused_imports, unused_variables)]
//! Tuning cases of the vision tower's projections: the patch stem
//! (`vision_patch_stem`) and the linears (`vision_linear`), each of one
//! kernel specialization of the projector's program over the matrices its
//! invocations project through, at the rows they take in an image of the
//! load's largest class. The epilogue operands (bias rows, the position
//! table, residual and gate rows, clamp bounds) are generated: they do not
//! bear on a configuration's timing or agreement.

use super::{EntryTuning, ModelInputs, PointShape, TuningLimits};
use std::collections::BTreeMap;
use crate::native::vision::element;
use crate::operators::vision::{VisionGeometry, VisionProjection, VisionRows};
use crate::{CatalogFailure, VisionKernel};
use magnitude_family_contracts::WeightRole;
use magnitude_kernels::{vision_linear, vision_patch_stem};
use seismic::{BuildError, Element, Tensor};


/// The static dimension `name` of `kernel`, which its plan fixes.
fn dimension(kernel: &VisionKernel, name: &str) -> Result<u64, String> {
    kernel
        .dimension(name)
        .ok_or_else(|| format!("the vision kernel fixes no dimension {name}"))
}

/// `vision_patch_stem` of one kernel specialization.
#[derive(Clone)]
pub(crate) struct VisionPatchStemTuning {
    kernel: VisionKernel,
    first: Element,
    next: Element,
    bias: Element,
    table: Element,
    geometry: VisionGeometry,
    /// The frames each invocation projects its patch rows through: the
    /// first frame's weight, and the further frame's where the stem has one.
    frames: Vec<(WeightRole, Option<WeightRole>)>,
}


/// Rows of a stem case's position table: the four corners each patch row
/// blends.
const TABLE_ROWS: u64 = 4;

impl VisionPatchStemTuning {
    /// The case of `kernel`, invoked as `projections` in a tower of
    /// `geometry` ([`crate::VisionProgramPlan`]).
    pub fn new(
        kernel: &VisionKernel,
        projections: &[VisionProjection],
        geometry: VisionGeometry,
    ) -> Result<Self, CatalogFailure> {
        let name = <vision_patch_stem::Entry as seismic::Entry>::NAME;
        Ok(Self {
            kernel: kernel.clone(),
            first: element(name, kernel, "W0")?,
            next: element(name, kernel, "W1")?,
            bias: element(name, kernel, "B")?,
            table: element(name, kernel, "PE")?,
            geometry,
            frames: projections
                .iter()
                .map(|projection| match (projection.rows, projection.weights.as_slice()) {
                    (VisionRows::Patches, [frame]) => (*frame, None),
                    (VisionRows::Patches, [frame, next]) => (*frame, Some(*next)),
                    other => panic!("a patch stem projects patch rows through one or two frames, not {other:?}"),
                })
                .collect(),
        })
    }

    fn elements(&self) -> vision_patch_stem::Elements {
        vision_patch_stem::Elements {
            W0: self.first,
            W1: self.next,
            B: self.bias,
            PE: self.table,
        }
    }
}

impl EntryTuning for VisionPatchStemTuning {
    type Entry = vision_patch_stem::Entry;


    fn bindings(&self) -> String {
        format!(
            "W0={},W1={},B={},PE={}",
            self.first.name(),
            self.next.name(),
            self.bias.name(),
            self.table.name()
        )
    }

    fn statics(&self, _inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        Ok(self.kernel.statics.clone())
    }





    generated_entry!(vision_patch_stem, this => this.elements());
}

/// `vision_linear` of one kernel specialization.
#[derive(Clone)]
pub(crate) struct VisionLinearTuning {
    kernel: VisionKernel,
    activation: Element,
    weight: Element,
    bias: Element,
    output: Element,
    geometry: VisionGeometry,
    /// The rows each invocation projects and the weight it projects them
    /// through.
    invocations: Vec<(VisionRows, WeightRole)>,
}


impl VisionLinearTuning {
    /// The case of `kernel`, invoked as `projections` in a tower of
    /// `geometry` ([`crate::VisionProgramPlan`]).
    pub fn new(
        kernel: &VisionKernel,
        projections: &[VisionProjection],
        geometry: VisionGeometry,
    ) -> Result<Self, CatalogFailure> {
        let name = <vision_linear::Entry as seismic::Entry>::NAME;
        let invocations = projections
            .iter()
            .map(|projection| match projection.weights.as_slice() {
                [weight] => (projection.rows, *weight),
                other => panic!("a vision linear projects through one weight, not {other:?}"),
            })
            .collect();
        Ok(Self {
            kernel: kernel.clone(),
            activation: element(name, kernel, "A")?,
            weight: element(name, kernel, "W")?,
            bias: element(name, kernel, "B")?,
            output: element(name, kernel, "Y")?,
            geometry,
            invocations,
        })
    }

    fn elements(&self) -> vision_linear::Elements {
        vision_linear::Elements {
            A: self.activation,
            W: self.weight,
            B: self.bias,
            Y: self.output,
        }
    }
}

impl EntryTuning for VisionLinearTuning {
    type Entry = vision_linear::Entry;


    fn bindings(&self) -> String {
        format!(
            "A={},W={},B={},Y={}",
            self.activation.name(),
            self.weight.name(),
            self.bias.name(),
            self.output.name()
        )
    }

    fn statics(&self, _inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        Ok(self.kernel.statics.clone())
    }





    generated_entry!(vision_linear, this => this.elements());
}
