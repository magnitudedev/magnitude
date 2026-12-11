#![allow(dead_code, unused_imports, unused_variables)]
//! Tuning case of a post-norm sublayer's output projection (`project_rows`
//! publishing F32 for the `post_norm_residual` row op). The row op itself has
//! no tuning parameters.

use super::cases::{packing_statics, projection_shape, scale_extent};
use super::{EntryTuning, ModelInputs, PointShape, TuningLimits, row_points};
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
        }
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
        ])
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





    generated_entry!(project_segments, this => this.elements());
}
