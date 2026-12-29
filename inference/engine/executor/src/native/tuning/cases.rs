//! Tuning cases of the dense feed-forward entries, and what every projection
//! case shares. Each case derives its static values from resident weight
//! shapes and model geometry, and builds every argument set from real
//! resident weights of distinct layers plus case-owned activations.

use super::{EntryTuning, ModelInputs, PointShape, TuningInputs, TuningLimits, UnitWork, row_points};
use magnitude_family_contracts::{GluLimit, WeightKind, WeightScope};
use magnitude_kernels::{dense_expand, dense_output, dense_up};
use seismic::{Element, Tensor};
use std::collections::BTreeMap;

fn dense_ffn_work(hidden: u64, features: u64, weights: Vec<Element>) -> UnitWork {
    UnitWork::Dense {
        rows: hidden.max(1),
        cols: features.max(1),
        groups: 1,
        weights,
    }
}

/// The static dimensions `[rows, columns]` a projection weight fixes, checked
/// to agree across every layer that shares the specialization.
pub(crate) fn projection_shape(
    inputs: &ModelInputs<'_>,
    scopes: &[WeightScope],
    kind: WeightKind,
) -> Result<(u64, u64), String> {
    let mut shape = None;
    for &scope in scopes {
        let (rows, columns) = match inputs.weight_shape(scope, kind)?[..] {
            [rows, columns] => (rows, columns),
            [columns] if kind == WeightKind::SharedRouter => (1, columns),
            _ => return Err(format!("{kind:?} of {scope:?} is not a matrix")),
        };
        match shape {
            None => shape = Some((rows, columns)),
            Some(expected) if expected != (rows, columns) => {
                return Err(format!(
                    "layers sharing one specialization disagree on {kind:?}: {expected:?} vs {:?}",
                    (rows, columns)
                ));
            }
            Some(_) => {}
        }
    }
    shape.ok_or_else(|| "a tuning case needs at least one layer".to_owned())
}

/// The extent of a projection weight's accumulator-scale port, checked to
/// agree across every layer that shares the specialization.
pub(crate) fn scale_extent(
    inputs: &ModelInputs<'_>,
    scopes: &[WeightScope],
    kind: WeightKind,
) -> Result<u64, String> {
    let mut extents = scopes
        .iter()
        .map(|&scope| inputs.scale_extent(scope, kind))
        .collect::<Result<Vec<_>, _>>()?;
    extents.dedup();
    match extents[..] {
        [extent] => Ok(extent),
        [] => Err("a tuning case needs at least one layer".into()),
        _ => Err(format!(
            "layers sharing one specialization disagree on {kind:?}'s scale: {extents:?}"
        )),
    }
}

pub(crate) fn scale_rows(
    inputs: &ModelInputs<'_>,
    scopes: &[WeightScope],
    kind: WeightKind,
) -> Result<u64, String> {
    let mut rows = scopes
        .iter()
        .map(|&scope| inputs.scale_rows(scope, kind))
        .collect::<Result<Vec<_>, _>>()?;
    rows.dedup();
    match rows[..] {
        [r] => Ok(r),
        [] => Err("a tuning case needs at least one layer".into()),
        _ => Err(format!(
            "layers sharing one specialization disagree on {kind:?}'s scale rows: {rows:?}"
        )),
    }
}

pub(crate) fn down_route_scale_extent(
    inputs: &ModelInputs<'_>,
    scopes: &[WeightScope],
) -> Result<u64, String> {
    let mut extents = scopes
        .iter()
        .map(|&scope| inputs.down_route_scale_extent(scope))
        .collect::<Result<Vec<_>, _>>()?;
    extents.dedup();
    match extents[..] {
        [extent] => Ok(extent),
        [] => Err("a tuning case needs at least one layer".into()),
        _ => Err(format!(
            "layers sharing one specialization disagree on ExpertDown route scale: {extents:?}"
        )),
    }
}

pub(crate) fn down_epilogue_scale(
    inputs: &ModelInputs<'_>,
    scopes: &[WeightScope],
) -> Result<(u64, u64), String> {
    let mut dims = scopes
        .iter()
        .map(|&scope| inputs.down_epilogue_scale(scope))
        .collect::<Result<Vec<_>, _>>()?;
    dims.dedup();
    match dims[..] {
        [d] => Ok(d),
        [] => Err("a tuning case needs at least one layer".into()),
        _ => Err(format!(
            "layers sharing one specialization disagree on ExpertDown epilogue scale: {dims:?}"
        )),
    }
}

/// The scale statics of a projection entry's weights: each named scale's
/// extent `scopes` share (`scale_extent`; 0 for a weight the entry does not
/// read, `None`).
pub(crate) fn scale_statics(
    inputs: &ModelInputs<'_>,
    scopes: &[WeightScope],
    scales: &[(&'static str, Option<WeightKind>)],
) -> Result<Vec<(&'static str, u64)>, String> {
    scales
        .iter()
        .map(|&(name, kind)| match kind {
            Some(kind) => Ok((name, scale_extent(inputs, scopes, kind)?)),
            None => Ok((name, 0)),
        })
        .collect()
}

/// The packing statics of a projection entry's weights: each named bound's
/// port extent `scopes` share (`WeightPlan::bound`; 0 for a weight the
/// entry does not read, `None`).
pub(crate) fn packing_statics(
    inputs: &ModelInputs<'_>,
    scopes: &[WeightScope],
    bounds: &[(&'static str, Option<WeightKind>)],
) -> Result<Vec<(&'static str, u64)>, String> {
    let mut statics = Vec::with_capacity(bounds.len());
    for &(name, kind) in bounds {
        let Some(kind) = kind else {
            statics.push((name, 0));
            continue;
        };
        let mut packings = scopes
            .iter()
            .map(|&scope| inputs.packing(scope, kind))
            .collect::<Result<Vec<_>, _>>()?;
        packings.dedup();
        let [extent] = packings[..] else {
            return Err(match packings.is_empty() {
                true => "a tuning case needs at least one layer".into(),
                false => format!(
                    "layers sharing one specialization disagree on {kind:?}'s packing: {packings:?}"
                ),
            });
        };
        statics.push((name, extent));
    }
    Ok(statics)
}

/// `dense_expand`: RMS prologue, paired gate/up projection, act·mul, over
/// the `gate_kind`/`up_kind` weights (a dense feed-forward's or a routed
/// operator's shared expert).
#[derive(Clone)]
pub(crate) struct DenseExpandTuning {
    pub hidden: u64,
    pub features: u64,
    pub norm: Element,
    pub gate: Element,
    pub up: Element,
    pub activation: Element,
    pub gate_kind: WeightKind,
    pub up_kind: WeightKind,
    /// The activation code (`functions.seismic`).
    pub function: i32,
    /// The `glu` clamp.
    pub limit: Option<GluLimit>,
    /// Every layer prepared with this specialization.
    pub scopes: Vec<WeightScope>,
    pub epsilon: f32,
    /// When true, inputs are already normalized (`PT = 1, NM = 0`).
    pub pre_normed: bool,
    /// Static `RHT` mode fused into `dense_expand` (`0` = none).
    pub rht: u64,
}

pub(crate) struct DenseExpandCase {
    residual: Tensor,
    out_rows: Tensor,
    norm: Tensor,
    gate: Tensor,
    up: Tensor,
    gate_scale: Tensor,
    up_scale: Tensor,
    gate_bound: Tensor,
    up_bound: Tensor,
    glu_limit: Tensor,
    rht: Tensor,
    epsilon: f32,
    function: i32,
}

impl DenseExpandTuning {
    fn elements(&self) -> dense_expand::Elements {
        dense_expand::Elements {
            NW: self.norm,
            GW: self.gate,
            UW: self.up,
            A: self.activation,
        }
    }
}

impl EntryTuning for DenseExpandTuning {
    type Entry = dense_expand::Entry;
    type Case = DenseExpandCase;

    fn row_dimension(&self) -> &'static str {
        "O"
    }

    fn launches(&self) -> usize {
        self.scopes.len()
    }

    fn bindings(&self) -> String {
        format!(
            "NW={},GW={},UW={},A={},function={}",
            self.norm.name(),
            self.gate.name(),
            self.up.name(),
            self.activation.name(),
            self.function
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (features, hidden) = projection_shape(inputs, &self.scopes, self.gate_kind)?;
        if projection_shape(inputs, &self.scopes, self.up_kind)? != (features, hidden) {
            return Err("dense gate and up shapes differ".into());
        }
        let (parts, norm_extent) = if self.pre_normed {
            (1, 0)
        } else if self.gate_kind == WeightKind::DenseGate {
            inputs.input_form(&self.scopes, hidden)?
        } else {
            (1, hidden)
        };
        let mut statics = vec![
            ("H", hidden),
            ("PT", parts),
            ("NM", norm_extent),
            ("F", features),
            ("GS", scale_extent(inputs, &self.scopes, self.gate_kind)?),
            ("US", scale_extent(inputs, &self.scopes, self.up_kind)?),
            ("LB", crate::operators::glu_limit_word(self.limit)),
            ("RHT", self.rht),
        ];
        statics.extend(packing_statics(
            inputs,
            &self.scopes,
            &[("GB", Some(self.gate_kind)), ("UB", Some(self.up_kind))],
        )?);
        Ok(statics)
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        dense_ffn_work(self.hidden, self.features, vec![self.gate, self.up])
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        row_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, seismic::BuildError> {
        let (parts, norm_extent) = if self.pre_normed {
            (1, 0)
        } else if self.gate_kind == WeightKind::DenseGate {
            inputs.input_form(&self.scopes, self.hidden)?
        } else {
            (1, self.hidden)
        };
        TuningInputs::rotation_scopes(&self.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let gate = inputs.weight(scope, self.gate_kind)?;
                let hidden = gate.extents()[1];
                let norm = if norm_extent > 0 {
                    inputs.weight(scope, WeightKind::InputNorm)?
                } else {
                    inputs.activation(self.norm, &[0], 0)?
                };
                Ok(DenseExpandCase {
                    residual: inputs.activation(
                        Element::f32(),
                        &[point.rows, parts * hidden],
                        index as u64 + 1,
                    )?,
                    out_rows: inputs.every_row(point.rows)?,
                    norm,
                    up: inputs.weight(scope, self.up_kind)?,
                    gate_scale: inputs.unit_scale(inputs.scale_extent(scope, self.gate_kind)?)?,
                    up_scale: inputs.unit_scale(inputs.scale_extent(scope, self.up_kind)?)?,
                    gate_bound: inputs.bound(scope, self.gate_kind)?,
                    up_bound: inputs.bound(scope, self.up_kind)?,
                    glu_limit: inputs.i32s(&[0, crate::operators::glu_limit_word(self.limit)], &[])?,
                    rht: inputs.i32s(&[0, self.rht], &[])?,
                    gate,
                    epsilon: self.epsilon,
                    function: self.function,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> dense_expand::Args<'a> {
        dense_expand::Args {
            residual: &case.residual,
            norm: &case.norm,
            gate_weight: &case.gate,
            up_weight: &case.up,
            out_rows: &case.out_rows,
            eps: case.epsilon,
            activation: case.function,
            gate_scale: &case.gate_scale,
            up_scale: &case.up_scale,
            gate_bound: &case.gate_bound,
            up_bound: &case.up_bound,
            glu_limit: &case.glu_limit,
            rht: &case.rht,
        }
    }

    generated_entry!(dense_expand, this => this.elements());
}

/// `dense_up`: RMS prologue, up-only projection, act (a routed operator's
/// up-only shared expert, or an up-only dense feed-forward).
#[derive(Clone)]
pub(crate) struct DenseUpTuning {
    pub hidden: u64,
    pub features: u64,
    pub norm: Element,
    pub up: Element,
    pub activation: Element,
    pub up_kind: WeightKind,
    /// The activation code (`functions.seismic`).
    pub function: i32,
    /// Every layer prepared with this specialization.
    pub scopes: Vec<WeightScope>,
    pub epsilon: f32,
}

pub(crate) struct DenseUpCase {
    residual: Tensor,
    out_rows: Tensor,
    norm: Tensor,
    up: Tensor,
    up_scale: Tensor,
    epsilon: f32,
    function: i32,
}

impl EntryTuning for DenseUpTuning {
    type Entry = dense_up::Entry;
    type Case = DenseUpCase;

    fn row_dimension(&self) -> &'static str {
        "O"
    }

    fn launches(&self) -> usize {
        self.scopes.len()
    }

    fn bindings(&self) -> String {
        format!(
            "NW={},UW={},A={},function={}",
            self.norm.name(),
            self.up.name(),
            self.activation.name(),
            self.function
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (features, hidden) = projection_shape(inputs, &self.scopes, self.up_kind)?;
        Ok(vec![
            ("H", hidden),
            ("F", features),
            ("US", scale_extent(inputs, &self.scopes, self.up_kind)?),
        ])
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        dense_ffn_work(self.hidden, self.features, vec![self.up])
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
                let up = inputs.weight(scope, self.up_kind)?;
                let hidden = up.extents()[1];
                Ok(DenseUpCase {
                    residual: inputs.activation(
                        Element::f32(),
                        &[point.rows, hidden],
                        index as u64 + 1,
                    )?,
                    out_rows: inputs.every_row(point.rows)?,
                    norm: inputs.weight(scope, WeightKind::InputNorm)?,
                    up,
                    up_scale: inputs.unit_scale(inputs.scale_extent(scope, self.up_kind)?)?,
                    epsilon: self.epsilon,
                    function: self.function,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> dense_up::Args<'a> {
        dense_up::Args {
            residual: &case.residual,
            norm: &case.norm,
            up_weight: &case.up,
            out_rows: &case.out_rows,
            eps: case.epsilon,
            activation: case.function,
            up_scale: &case.up_scale,
        }
    }

    generated_entry!(dense_up, this => dense_up::Elements {
        NW: this.norm,
        UW: this.up,
        A: this.activation,
    });
}

/// `dense_output`: the `down_kind` projection plus residual (a dense or
/// shared expert's down projection, or a latent operator's up projection).
#[derive(Clone)]
pub(crate) struct DenseOutputTuning {
    pub hidden: u64,
    pub features: u64,
    pub down: Element,
    pub activation: Element,
    pub down_kind: WeightKind,
    pub scopes: Vec<WeightScope>,
    /// Per-row inject extent (`IN`) for non-`DenseDown` callers (1 for
    /// sigmoid-gated shared expert, 0 otherwise).
    pub inject_width: u64,
}

pub(crate) struct DenseOutputCase {
    residual: Tensor,
    inject: Tensor,
    product: Tensor,
    down: Tensor,
    out_rows: Tensor,
    down_scale: Tensor,
    down_bound: Tensor,
}

impl DenseOutputTuning {
    fn elements(&self) -> dense_output::Elements {
        dense_output::Elements {
            DW: self.down,
            A: self.activation,
        }
    }
}

impl EntryTuning for DenseOutputTuning {
    type Entry = dense_output::Entry;
    type Case = DenseOutputCase;

    fn row_dimension(&self) -> &'static str {
        "O"
    }

    fn launches(&self) -> usize {
        self.scopes.len()
    }

    fn bindings(&self) -> String {
        format!("DW={},A={}", self.down.name(), self.activation.name())
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (hidden, features) = projection_shape(inputs, &self.scopes, self.down_kind)?;
        let (streams, inject) = if self.down_kind == WeightKind::DenseDown {
            inputs.join(&self.scopes)?
        } else {
            (1, self.inject_width)
        };
        let mut statics = vec![
            ("H", hidden),
            ("SN", streams),
            ("IN", inject),
            ("F", features),
            ("DS", scale_extent(inputs, &self.scopes, self.down_kind)?),
        ];
        statics.extend(packing_statics(
            inputs,
            &self.scopes,
            &[("DB", Some(self.down_kind))],
        )?);
        Ok(statics)
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        dense_ffn_work(self.hidden, self.features, vec![self.down])
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        row_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, seismic::BuildError> {
        let (streams, inject_width) = if self.down_kind == WeightKind::DenseDown {
            inputs.join(&self.scopes)?
        } else {
            (1, self.inject_width)
        };
        TuningInputs::rotation_scopes(&self.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let down = inputs.weight(scope, self.down_kind)?;
                let (hidden, features) = (down.extents()[0], down.extents()[1]);
                Ok(DenseOutputCase {
                    residual: inputs.activation(
                        Element::f32(),
                        &[point.rows, streams * hidden],
                        2 * index as u64 + 1,
                    )?,
                    inject: inputs.activation(
                        Element::f32(),
                        &[point.rows, inject_width],
                        2 * index as u64 + 3,
                    )?,
                    product: inputs.activation(
                        self.activation,
                        &[point.rows, features],
                        2 * index as u64 + 2,
                    )?,
                    out_rows: inputs.every_row(point.rows)?,
                    down_scale: inputs.unit_scale(inputs.scale_extent(scope, self.down_kind)?)?,
                    down_bound: inputs.bound(scope, self.down_kind)?,
                    down,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> dense_output::Args<'a> {
        dense_output::Args {
            residual: &case.residual,
            inject: &case.inject,
            product: &case.product,
            down_weight: &case.down,
            out_rows: &case.out_rows,
            down_scale: &case.down_scale,
            down_bound: &case.down_bound,
        }
    }

    generated_entry!(dense_output, this => this.elements());
}
