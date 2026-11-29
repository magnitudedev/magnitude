//! Tuning case of a post-norm sublayer's output projection (`project_rows`
//! publishing F32 for the `post_norm_residual` row op). The row op itself has
//! no tuning parameters.

use super::cases::{packing_statics, projection_shape, scale_extent};
use super::{EntryTuning, ModelInputs, PointShape, TuningInputs, TuningLimits, row_points};
use magnitude_family_contracts::{WeightKind, WeightScope};
use magnitude_kernels::{project_rows, project_segments};
use seismic::{Element, Tensor};

/// `project_rows` of one sublayer output projection (`kind`: the attention
/// output or the dense down projection), activation rows in, F32 rows out.
#[derive(Clone)]
pub(crate) struct ProjectRowsTuning {
    pub weight: Element,
    pub activation: Element,
    pub kind: WeightKind,
    /// The weight's groups (`project_rows`' G): 1 but for a block-diagonal
    /// weight, whose rows split into `groups` blocks each projecting its own
    /// run of the input row.
    pub groups: u64,
    /// The published element: F32 for a post-norm row op, activations for a
    /// latent down projection.
    pub output: Element,
    /// Every layer prepared with this specialization.
    pub scopes: Vec<WeightScope>,
}

pub(crate) struct ProjectRowsCase {
    source: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    weight_bound: Tensor,
}

impl ProjectRowsTuning {
    fn elements(&self) -> project_rows::Elements {
        project_rows::Elements {
            A: self.activation,
            W: self.weight,
            Y: self.output,
        }
    }
}

impl EntryTuning for ProjectRowsTuning {
    type Entry = project_rows::Entry;
    type Case = ProjectRowsCase;

    fn launches(&self) -> usize {
        self.scopes.len()
    }

    fn bindings(&self) -> String {
        format!(
            "A={},W={},Y={}",
            self.activation.name(),
            self.weight.name(),
            self.output.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (outputs, inputs_width) = projection_shape(inputs, &self.scopes, self.kind)?;
        if self.groups == 0 || !outputs.is_multiple_of(self.groups) {
            return Err(format!(
                "{} weight rows do not split into {} groups",
                outputs, self.groups
            ));
        }
        let mut statics = vec![
            ("G", self.groups),
            ("K", inputs_width),
            ("N", outputs / self.groups),
            ("WS", scale_extent(inputs, &self.scopes, self.kind)?),
        ];
        statics.extend(packing_statics(
            inputs,
            &self.scopes,
            &[("WB", Some(self.kind))],
        )?);
        Ok(statics)
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        row_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, seismic::BuildError> {
        TuningInputs::rotation_scopes(&self.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let weight = inputs.weight(scope, self.kind)?;
                let width = weight.extents()[1];
                Ok(ProjectRowsCase {
                    source: inputs.activation(
                        self.activation,
                        &[point.rows, self.groups * width],
                        index as u64 + 1,
                    )?,
                    weight,
                    weight_scale: inputs.unit_scale(inputs.scale_extent(scope, self.kind)?)?,
                    weight_bound: inputs.bound(scope, self.kind)?,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> project_rows::Args<'a> {
        project_rows::Args {
            source: &case.source,
            weight: &case.weight,
            weight_scale: &case.weight_scale,
            weight_bound: &case.weight_bound,
        }
    }

    generated_entry!(project_rows, this => this.elements());
}

/// `project_segments` fusing 2-way, 3-way, or 4-way plain projections sharing
/// one activation input (`kinds` holds `Some(kind)` for active segments and
/// `None` for trailing empty segments).
#[derive(Clone)]
pub(crate) struct ProjectSegmentsTuning {
    pub weights: [Element; 4],
    pub activation: Element,
    pub kinds: [Option<WeightKind>; 4],
    pub output: Element,
    pub scopes: Vec<WeightScope>,
}

pub(crate) struct ProjectSegmentsCase {
    source: Tensor,
    w0: Tensor,
    w1: Tensor,
    w2: Tensor,
    w3: Tensor,
    w0_scale: Tensor,
    w1_scale: Tensor,
    w2_scale: Tensor,
    w3_scale: Tensor,
    w0_bound: Tensor,
    w1_bound: Tensor,
    w2_bound: Tensor,
    w3_bound: Tensor,
}

impl ProjectSegmentsTuning {
    fn elements(&self) -> project_segments::Elements {
        project_segments::Elements {
            A: self.activation,
            W0: self.weights[0],
            W1: self.weights[1],
            W2: self.weights[2],
            W3: self.weights[3],
            Y: self.output,
        }
    }
}

impl EntryTuning for ProjectSegmentsTuning {
    type Entry = project_segments::Entry;
    type Case = ProjectSegmentsCase;

    fn launches(&self) -> usize {
        self.scopes.len()
    }

    fn bindings(&self) -> String {
        format!(
            "A={},W0={},W1={},W2={},W3={},Y={}",
            self.activation.name(),
            self.weights[0].name(),
            self.weights[1].name(),
            self.weights[2].name(),
            self.weights[3].name(),
            self.output.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let first_kind = self.kinds[0].ok_or("project_segments requires at least one weight")?;
        let (_, inputs_width) = projection_shape(inputs, &self.scopes, first_kind)?;
        let seg = |kind: Option<WeightKind>| -> Result<(u64, u64), String> {
            match kind {
                Some(kind) => {
                    let (rows, cols) = projection_shape(inputs, &self.scopes, kind)?;
                    if cols != inputs_width {
                        return Err(format!(
                            "project_segments weight {kind:?} input width {cols} != {inputs_width}"
                        ));
                    }
                    Ok((rows, scale_extent(inputs, &self.scopes, kind)?))
                }
                None => Ok((0, 0)),
            }
        };
        let (n0, ws0) = seg(self.kinds[0])?;
        let (n1, ws1) = seg(self.kinds[1])?;
        let (n2, ws2) = seg(self.kinds[2])?;
        let (n3, ws3) = seg(self.kinds[3])?;
        let mut statics = vec![
            ("K", inputs_width),
            ("N0", n0),
            ("N1", n1),
            ("N2", n2),
            ("N3", n3),
            ("WS0", ws0),
            ("WS1", ws1),
            ("WS2", ws2),
            ("WS3", ws3),
        ];
        statics.extend(packing_statics(
            inputs,
            &self.scopes,
            &[
                ("WB0", self.kinds[0]),
                ("WB1", self.kinds[1]),
                ("WB2", self.kinds[2]),
                ("WB3", self.kinds[3]),
            ],
        )?);
        Ok(statics)
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        row_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, seismic::BuildError> {
        let first_kind = self.kinds[0].expect("project_segments requires w0");
        TuningInputs::rotation_scopes(&self.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let w0 = inputs.weight(scope, first_kind)?;
                let width = w0.extents()[1];
                let load_seg = |inputs: &mut TuningInputs<'_, '_>,
                                kind: Option<WeightKind>|
                 -> Result<(Tensor, Tensor, Tensor), seismic::BuildError> {
                    match kind {
                        Some(kind) => Ok((
                            inputs.weight(scope, kind)?,
                            inputs.unit_scale(inputs.scale_extent(scope, kind)?)?,
                            inputs.bound(scope, kind)?,
                        )),
                        None => Ok((
                            w0.slice_leading(0, 0)
                                .map_err(|e| seismic::BuildError::Failed(e.to_string()))?,
                            inputs.unit_scale(0)?,
                            inputs.unit_scale(0)?,
                        )),
                    }
                };
                let w0_scale = inputs.unit_scale(inputs.scale_extent(scope, first_kind)?)?;
                let w0_bound = inputs.bound(scope, first_kind)?;
                let (w1, w1_scale, w1_bound) = load_seg(inputs, self.kinds[1])?;
                let (w2, w2_scale, w2_bound) = load_seg(inputs, self.kinds[2])?;
                let (w3, w3_scale, w3_bound) = load_seg(inputs, self.kinds[3])?;
                Ok(ProjectSegmentsCase {
                    source: inputs.activation(
                        self.activation,
                        &[point.rows, width],
                        index as u64 + 1,
                    )?,
                    w0,
                    w1,
                    w2,
                    w3,
                    w0_scale,
                    w1_scale,
                    w2_scale,
                    w3_scale,
                    w0_bound,
                    w1_bound,
                    w2_bound,
                    w3_bound,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> project_segments::Args<'a> {
        project_segments::Args {
            source: &case.source,
            w0: &case.w0,
            w1: &case.w1,
            w2: &case.w2,
            w3: &case.w3,
            w0_scale: &case.w0_scale,
            w1_scale: &case.w1_scale,
            w2_scale: &case.w2_scale,
            w3_scale: &case.w3_scale,
            w0_bound: &case.w0_bound,
            w1_bound: &case.w1_bound,
            w2_bound: &case.w2_bound,
            w3_bound: &case.w3_bound,
        }
    }

    generated_entry!(project_segments, this => this.elements());
}
