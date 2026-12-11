#![allow(dead_code, unused_imports, unused_variables)]
//! Tuning cases of the dense feed-forward entries, and what every projection
//! case shares. Each case derives its static values from resident weight
//! shapes and model geometry, and builds every argument set from real
//! resident weights of distinct layers plus case-owned activations.

use super::{EntryTuning, ModelInputs, PointShape, TuningLimits, row_points};
use magnitude_family_contracts::{GluLimit, WeightKind, WeightScope};
use magnitude_kernels::{dense_expand, dense_output, dense_up};
use seismic::{Element, Tensor};
use std::collections::BTreeMap;


/// The static dimensions `[rows, columns]` a projection weight fixes, checked
/// to agree across every layer that shares the specialization.
pub(crate) fn projection_shape(
    inputs: &ModelInputs<'_>,
    scopes: &[WeightScope],
    kind: WeightKind,
) -> Result<(u64, u64), String> {
    let mut shape = None;
    for &scope in scopes {
        let [rows, columns] = inputs.weight_shape(scope, kind)?[..] else {
            return Err(format!("{kind:?} of {scope:?} is not a matrix"));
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
        ];
        statics.extend(packing_statics(
            inputs,
            &self.scopes,
            &[("GB", Some(self.gate_kind)), ("UB", Some(self.up_kind))],
        )?);
        Ok(statics)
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


impl EntryTuning for DenseUpTuning {
    type Entry = dense_up::Entry;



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



    fn bindings(&self) -> String {
        format!("DW={},A={}", self.down.name(), self.activation.name())
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (hidden, features) = projection_shape(inputs, &self.scopes, self.down_kind)?;
        let (streams, inject) = if self.down_kind == WeightKind::DenseDown {
            inputs.join(&self.scopes)?
        } else {
            (1, 0)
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





    generated_entry!(dense_output, this => this.elements());
}
