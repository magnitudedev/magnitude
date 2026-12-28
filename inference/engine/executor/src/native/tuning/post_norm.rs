//! Tuning case of a post-norm sublayer's output projection (`project_rows`
//! publishing F32 for the `post_norm_residual` row op). The row op itself has
//! no tuning parameters.

use super::cases::{packing_statics, projection_shape, scale_extent};
use super::{EntryTuning, ModelInputs, PointShape, TuningInputs, TuningLimits, UnitWork, row_points};
use magnitude_family_contracts::{WeightKind, WeightScope};
use magnitude_kernels::{project_rows, project_segments};
use seismic::{Element, Tensor};
use std::collections::BTreeMap;

/// One semantic caller class sharing a physical `project_rows` specialization:
/// either a single stored weight (`kinds.len() == 1`) or runtime row-stacked
/// dense unscaled unbounded weights (`kinds.len() > 1`, e.g. `SplitQkv` `G = 3`
/// `W_down` or `[gain; forget]`), together with every scope that invokes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProjectRowsCaller {
    pub kinds: Vec<WeightKind>,
    pub scopes: Vec<WeightScope>,
}

impl ProjectRowsCaller {
    pub(crate) fn single(kind: WeightKind, scopes: Vec<WeightScope>) -> Self {
        Self {
            kinds: vec![kind],
            scopes,
        }
    }
}

/// `project_rows` of one physical `(A, W, Y, G, K, N, WS, WB)` specialization,
/// retaining every served semantic caller class so qualification checks every
/// caller class's real weights.
#[derive(Clone)]
pub(crate) struct ProjectRowsTuning {
    pub weight: Element,
    pub activation: Element,
    /// The weight's groups (`project_rows`' G): 1 but for a block-diagonal
    /// weight, whose rows split into `groups` blocks each projecting its own
    /// run of the input row.
    pub groups: u64,
    /// The published element: F32 for a post-norm row op, activations for a
    /// latent down projection.
    pub output: Element,
    /// Every semantic caller class sharing this physical specialization.
    pub callers: Vec<ProjectRowsCaller>,
    /// Static `RHT` mode fused into `project_rows` (`0` = none).
    pub rht: u64,
}

pub(crate) struct ProjectRowsCase {
    source: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    weight_bound: Tensor,
    rht: Tensor,
}

impl ProjectRowsTuning {
    pub(crate) fn single(
        weight: Element,
        activation: Element,
        kind: WeightKind,
        groups: u64,
        output: Element,
        scopes: Vec<WeightScope>,
    ) -> Self {
        Self {
            weight,
            activation,
            groups,
            output,
            callers: vec![ProjectRowsCaller::single(kind, scopes)],
            rht: 0,
        }
    }

    pub(crate) fn with_rht(mut self, rht: u64) -> Self {
        self.rht = rht;
        self
    }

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
        self.callers.iter().map(|caller| caller.scopes.len()).sum()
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
        if self.callers.is_empty() {
            return Err("project_rows tuning case requires at least one caller".into());
        }
        if self.groups == 0 {
            return Err("project_rows requires non-zero groups".into());
        }
        let mut expected: Option<(u64, u64, u64, u64)> = None;
        for caller in &self.callers {
            let (outputs, inputs_width, ws, wb) = match caller.kinds.as_slice() {
                [] => {
                    return Err("project_rows caller requires at least one weight kind".into());
                }
                [kind] => {
                    let (rows, width) = projection_shape(inputs, &caller.scopes, *kind)?;
                    let ws = scale_extent(inputs, &caller.scopes, *kind)?;
                    let wb = packing_statics(inputs, &caller.scopes, &[("WB", Some(*kind))])?[0].1;
                    (rows, width, ws, wb)
                }
                stacked => {
                    let mut total_rows = 0u64;
                    let mut width = None;
                    for &kind in stacked {
                        let (rows, cols) = projection_shape(inputs, &caller.scopes, kind)?;
                        match width {
                            None => width = Some(cols),
                            Some(w) if w != cols => {
                                return Err(format!(
                                    "stacked project_rows weight {kind:?} width {cols} != {w}"
                                ));
                            }
                            Some(_) => {}
                        }
                        if scale_extent(inputs, &caller.scopes, kind)? != 0 {
                            return Err(format!(
                                "stacked project_rows weight {kind:?} must be unscaled"
                            ));
                        }
                        if packing_statics(inputs, &caller.scopes, &[("WB", Some(kind))])?[0].1 != 0
                        {
                            return Err(format!(
                                "stacked project_rows weight {kind:?} must be unbounded"
                            ));
                        }
                        total_rows = total_rows
                            .checked_add(rows)
                            .ok_or_else(|| "stacked weight rows overflow".to_owned())?;
                    }
                    (total_rows, width.expect("non-empty stacked kinds"), 0, 0)
                }
            };
            if !outputs.is_multiple_of(self.groups) {
                return Err(format!(
                    "{} weight rows do not split into {} groups",
                    outputs, self.groups
                ));
            }
            let shape = (inputs_width, outputs / self.groups, ws, wb);
            match expected {
                None => expected = Some(shape),
                Some(prev) if prev != shape => {
                    return Err(format!(
                        "project_rows callers sharing one specialization disagree: {prev:?} vs {shape:?}"
                    ));
                }
                Some(_) => {}
            }
        }
        let (k, n, ws, wb) = expected.expect("at least one caller");
        Ok(vec![
            ("G", self.groups),
            ("K", k),
            ("N", n),
            ("WS", ws),
            ("WB", wb),
            ("RHT", self.rht),
        ])
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Dense {
            rows: statics.get("K").copied().unwrap_or(1).max(1),
            cols: statics.get("N").copied().unwrap_or(1).max(1),
            groups: self.groups.max(1),
            weights: vec![self.weight],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        row_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, seismic::BuildError> {
        let mut cases = Vec::new();
        for caller in &self.callers {
            for scope in TuningInputs::rotation_scopes(&caller.scopes, point) {
                let (weight, weight_scale, weight_bound) = match caller.kinds.as_slice() {
                    [kind] => {
                        let raw = inputs.weight(scope, *kind)?;
                        let weight = match raw.extents()[..] {
                            [width] if *kind == WeightKind::SharedRouter => {
                                raw.reshape(&[1, width]).map_err(|e| e.to_string())?
                            }
                            _ => raw,
                        };
                        (
                            weight,
                            inputs.unit_scale(inputs.scale_extent(scope, *kind)?)?,
                            inputs.bound(scope, *kind)?,
                        )
                    }
                    stacked => (
                        inputs.stack_weights(scope, stacked)?,
                        inputs.unit_scale(0)?,
                        inputs.unit_scale(0)?,
                    ),
                };
                let width = weight.extents()[1];
                let seed = cases.len() as u64 + 1;
                cases.push(ProjectRowsCase {
                    source: inputs.activation(
                        self.activation,
                        &[point.rows, self.groups * width],
                        seed,
                    )?,
                    weight,
                    weight_scale,
                    weight_bound,
                    rht: inputs.i32s(&[0, self.rht], &[])?,
                });
            }
        }
        Ok(cases)
    }

    fn args<'a>(case: &'a mut Self::Case) -> project_rows::Args<'a> {
        project_rows::Args {
            source: &case.source,
            weight: &case.weight,
            weight_scale: &case.weight_scale,
            weight_bound: &case.weight_bound,
            rht: &case.rht,
        }
    }

    generated_entry!(project_rows, this => this.elements());
}

/// One semantic caller class sharing a physical `project_segments`
/// specialization: its 2..=4 segment `WeightKind`s and every scope that
/// invokes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProjectSegmentsCaller {
    pub kinds: [Option<WeightKind>; 4],
    pub scopes: Vec<WeightScope>,
}

/// `project_segments` fusing 2-way, 3-way, or 4-way plain projections sharing
/// one activation input, retaining every served semantic caller class sharing
/// the physical key so qualification checks every caller class's real weights.
#[derive(Clone)]
pub(crate) struct ProjectSegmentsTuning {
    pub weights: [Element; 4],
    pub activation: Element,
    pub output: Element,
    pub callers: Vec<ProjectSegmentsCaller>,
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
        self.callers.iter().map(|caller| caller.scopes.len()).sum()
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
        if self.callers.is_empty() {
            return Err("project_segments tuning case requires at least one caller".into());
        }
        let mut expected: Option<Vec<(&'static str, u64)>> = None;
        for caller in &self.callers {
            let first_kind = caller.kinds[0]
                .ok_or("project_segments requires at least one weight")?;
            let (_, inputs_width) = projection_shape(inputs, &caller.scopes, first_kind)?;
            let seg = |kind: Option<WeightKind>| -> Result<(u64, u64), String> {
                match kind {
                    Some(kind) => {
                        let (rows, cols) = projection_shape(inputs, &caller.scopes, kind)?;
                        if cols != inputs_width {
                            return Err(format!(
                                "project_segments weight {kind:?} input width {cols} != {inputs_width}"
                            ));
                        }
                        Ok((rows, scale_extent(inputs, &caller.scopes, kind)?))
                    }
                    None => Ok((0, 0)),
                }
            };
            let (n0, ws0) = seg(caller.kinds[0])?;
            let (n1, ws1) = seg(caller.kinds[1])?;
            let (n2, ws2) = seg(caller.kinds[2])?;
            let (n3, ws3) = seg(caller.kinds[3])?;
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
                &caller.scopes,
                &[
                    ("WB0", caller.kinds[0]),
                    ("WB1", caller.kinds[1]),
                    ("WB2", caller.kinds[2]),
                    ("WB3", caller.kinds[3]),
                ],
            )?);
            match &expected {
                None => expected = Some(statics),
                Some(prev) if *prev != statics => {
                    return Err(format!(
                        "project_segments callers sharing one specialization disagree: {prev:?} vs {statics:?}"
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(expected.expect("at least one caller"))
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        let k = statics.get("K").copied().unwrap_or(1).max(1);
        let segments = ["N0", "N1", "N2", "N3"]
            .into_iter()
            .zip(self.weights)
            .filter_map(|(key, weight)| statics.get(key).copied().filter(|&n| n > 0).map(|n| (n, weight)))
            .collect();
        UnitWork::Segments { k, g: 1, segments }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        row_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, seismic::BuildError> {
        let mut cases = Vec::new();
        for caller in &self.callers {
            let first_kind = caller.kinds[0].expect("project_segments requires w0");
            for scope in TuningInputs::rotation_scopes(&caller.scopes, point) {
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
                let (w1, w1_scale, w1_bound) = load_seg(inputs, caller.kinds[1])?;
                let (w2, w2_scale, w2_bound) = load_seg(inputs, caller.kinds[2])?;
                let (w3, w3_scale, w3_bound) = load_seg(inputs, caller.kinds[3])?;
                let seed = cases.len() as u64 + 1;
                cases.push(ProjectSegmentsCase {
                    source: inputs.activation(self.activation, &[point.rows, width], seed)?,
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
                });
            }
        }
        Ok(cases)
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
