//! Tuning cases of the recurrent block: the normed segmented input
//! projection, the in-place state advance publishing the gated rows
//! (`gated_delta_step` below [`CHUNKED_ROWS`] rows, `gated_delta_chunk` from
//! there), and the plain residual output projection (`attention_output`); on
//! a backend of the convolved step form, `gated_delta_project_convolved` and
//! `gated_delta_step_convolved` below [`CHUNKED_ROWS`] rows. A Kimi Delta
//! Attention layer's cases are its own: its projection (`attention_project`),
//! and `kimi_delta_step` and `kimi_delta_chunk` over its per-channel decay
//! (its up projections are `ProjectRowsTuning`'s).
//!
//! The state entries write the layer's window and delta arenas in place. Each
//! argument set owns small arenas of three banks (the zero seed, the bank the
//! slot reads, the bank it publishes to), filled with pseudo-random state; the
//! published bank is the case state restored before each validation run.

use super::attention::{segment_bounds, segment_scales};
use super::cases::{packing_statics, projection_shape, scale_extent, scale_statics};
use super::{
    CaseState, EntryTuning, ModelInputs, PointShape, TuningInputs, TuningLimits, UnitWork,
    row_points, served_row_points,
};
use std::collections::BTreeMap;
use crate::operators::gated_delta::{self, graph::CHUNKED_ROWS};
use magnitude_family_contracts::{Operator, RecurrentHeadMapping, WeightKind, WeightScope};
use magnitude_kernels::{
    attention_output, attention_project, delta_product_chunk, delta_product_project,
    delta_product_project_convolved, delta_product_step, delta_product_step_convolved,
    gated_delta_chunk, gated_delta_project, gated_delta_project_convolved,
    gated_delta_step, gated_delta_step_convolved, kimi_delta_chunk, kimi_delta_step,
};
use seismic::{BuildError, Element, Tensor};

/// Banks of a tuning arena: the zero seed, the bank the slot reads and the
/// bank it publishes to.
const TUNING_BANKS: u64 = 3;
/// The bank each tuning slot publishes to; the only bank a state entry writes.
const PUBLISHED_BANK: u64 = 2;

/// The recurrent geometry a specialization fixes, and every layer sharing it.
#[derive(Clone)]
pub(crate) struct RecurrentShape {
    pub key_heads: u64,
    pub value_heads: u64,
    pub width: u64,
    /// Value head width (`DV`): equals `width` for GDN/KDA, distinct for DeltaProduct.
    pub value_width: u64,
    /// Householder reflections per token (`P`): 1 for GDN/KDA, `householder_steps` for DeltaProduct.
    pub householder_steps: u64,
    pub convolution_width: u64,
    /// Log-decays per value head and row (`GatedDelta::decay_width`).
    pub decay_width: u64,
    pub scopes: Vec<WeightScope>,
}

impl RecurrentShape {
    fn channels(&self) -> u64 {
        (1 + self.householder_steps) * self.key_heads * self.width
            + self.householder_steps * self.value_heads * self.value_width
    }

    fn projection_width(&self) -> u64 {
        self.channels()
            + self.value_heads * self.value_width
            + (1 + self.householder_steps) * self.value_heads
    }

    /// `H`, `NK`, `NV`, `W`, with the hidden width read from every layer's
    /// qkv weight (`[rows, H]`).
    fn projection_statics(
        &self,
        inputs: &ModelInputs<'_>,
        pre_normed: bool,
    ) -> Result<Vec<(&'static str, u64)>, String> {
        let (_, hidden) =
            projection_shape(inputs, &self.scopes, WeightKind::RecurrentQueryKeyValue)?;
        let (parts, norm) = if pre_normed {
            (1, 0)
        } else {
            inputs.input_form(&self.scopes, hidden)?
        };
        Ok(vec![
            ("H", hidden),
            ("NK", self.key_heads),
            ("NV", self.value_heads),
            ("W", self.width),
            ("PT", parts),
            ("NM", norm),
        ])
    }

    /// `H`, `PT`, `NM`, `NK`, `NV`, `DK`, `DV`, `P` for `delta_product_project`.
    fn delta_product_projection_statics(
        &self,
        inputs: &ModelInputs<'_>,
    ) -> Result<Vec<(&'static str, u64)>, String> {
        let (_, hidden) =
            projection_shape(inputs, &self.scopes, WeightKind::RecurrentQueryKeyValue)?;
        let (parts, norm) = inputs.input_form(&self.scopes, hidden)?;
        Ok(vec![
            ("H", hidden),
            ("PT", parts),
            ("NM", norm),
            ("NK", self.key_heads),
            ("NV", self.value_heads),
            ("DK", self.width),
            ("DV", self.value_width),
            ("P", self.householder_steps),
        ])
    }

    fn state_statics(&self) -> Vec<(&'static str, u64)> {
        vec![
            ("NK", self.key_heads),
            ("NV", self.value_heads),
            ("W", self.width),
            ("C", self.convolution_width),
        ]
    }

    fn delta_product_state_statics(&self) -> Vec<(&'static str, u64)> {
        vec![
            ("NK", self.key_heads),
            ("NV", self.value_heads),
            ("DK", self.width),
            ("DV", self.value_width),
            ("P", self.householder_steps),
            ("C", self.convolution_width),
        ]
    }
}

/// `gated_delta_project`: RMS prologue, segmented qkv | z | alpha | beta.
#[derive(Clone)]
pub(crate) struct RecurrentProjectTuning {
    pub norm: Element,
    pub qkv: Element,
    pub gate: Element,
    pub alpha: Element,
    pub beta: Element,
    pub activation: Element,
    pub shape: RecurrentShape,
    pub epsilon: f32,
    /// True when pre-normalized and rotated ahead of `gated_delta_project` (`PT = 1, NM = 0`).
    pub pre_normed: bool,
    /// Static `(RHT, RHT_MASK)` fused into `gated_delta_project*` (`(0, 0)` = none).
    pub rht: (u64, u64),
}

pub(crate) struct RecurrentProjectCase {
    hidden: Tensor,
    norm: Tensor,
    qkv: Tensor,
    gate: Tensor,
    alpha: Tensor,
    beta: Tensor,
    epsilon: f32,
    qkv_scale: Tensor,
    gate_scale: Tensor,
    qkv_bound: Tensor,
    gate_bound: Tensor,
    rht: Tensor,
}

impl RecurrentProjectTuning {
    fn elements(&self) -> gated_delta_project::Elements {
        gated_delta_project::Elements {
            NW: self.norm,
            QW: self.qkv,
            GW: self.gate,
            AW: self.alpha,
            BW: self.beta,
            A: self.activation,
        }
    }
}

impl EntryTuning for RecurrentProjectTuning {
    type Entry = gated_delta_project::Entry;
    type Case = RecurrentProjectCase;

    fn launches(&self) -> usize {
        self.shape.scopes.len()
    }

    fn bindings(&self) -> String {
        format!(
            "NW={},QW={},GW={},AW={},BW={},A={}",
            self.norm.name(),
            self.qkv.name(),
            self.gate.name(),
            self.alpha.name(),
            self.beta.name(),
            self.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let scopes = &self.shape.scopes;
        let mut statics = self.shape.projection_statics(inputs, self.pre_normed)?;
        statics.extend(scale_statics(
            inputs,
            scopes,
            &[
                ("QS", Some(WeightKind::RecurrentQueryKeyValue)),
                ("ZS", Some(WeightKind::RecurrentGate)),
            ],
        )?);
        statics.extend(packing_statics(
            inputs,
            scopes,
            &[
                ("QB", Some(WeightKind::RecurrentQueryKeyValue)),
                ("ZB", Some(WeightKind::RecurrentGate)),
            ],
        )?);
        statics.extend([("RHT", self.rht.0), ("RHT_MASK", self.rht.1)]);
        Ok(statics)
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        let shape = &self.shape;
        let k = statics.get("H").copied().unwrap_or(1).max(1);
        UnitWork::Segments {
            k,
            g: 1,
            segments: vec![
                (shape.channels(), self.qkv),
                (shape.value_heads * shape.width, self.gate),
                (shape.value_heads, self.alpha),
                (shape.value_heads, self.beta),
            ],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        row_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        TuningInputs::rotation_scopes(&self.shape.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let qkv = inputs.weight(scope, WeightKind::RecurrentQueryKeyValue)?;
                let hidden = qkv.extents()[1];
                let (parts, norm) = if self.pre_normed {
                    (1, 0)
                } else {
                    inputs.input_form(&self.shape.scopes, hidden)?
                };
                Ok(RecurrentProjectCase {
                    hidden: inputs.activation(
                        Element::f32(),
                        &[point.rows, parts * hidden],
                        index as u64 + 1,
                    )?,
                    norm: inputs.input_norm(scope, WeightKind::InputNorm, self.norm, norm)?,
                    gate: inputs.weight(scope, WeightKind::RecurrentGate)?,
                    alpha: inputs.weight(scope, WeightKind::RecurrentAlpha)?,
                    beta: inputs.weight(scope, WeightKind::RecurrentBeta)?,
                    qkv_scale: inputs.unit_scale(inputs.scale_extent(scope, WeightKind::RecurrentQueryKeyValue)?)?,
                    gate_scale: inputs.unit_scale(inputs.scale_extent(scope, WeightKind::RecurrentGate)?)?,
                    qkv_bound: inputs.bound(scope, WeightKind::RecurrentQueryKeyValue)?,
                    gate_bound: inputs.bound(scope, WeightKind::RecurrentGate)?,
                    rht: Tensor::from_host(
                        inputs.charges,
                        Element::i32(),
                        &[0, self.rht.0, self.rht.1],
                        &[],
                    )
                    .map_err(|error| error.to_string())?,
                    qkv,
                    epsilon: self.epsilon,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> gated_delta_project::Args<'a> {
        gated_delta_project::Args {
            hidden: &case.hidden,
            input_norm: &case.norm,
            qkv_weight: &case.qkv,
            gate_weight: &case.gate,
            alpha_weight: &case.alpha,
            beta_weight: &case.beta,
            epsilon: case.epsilon,
            qkv_scale: &case.qkv_scale,
            gate_scale: &case.gate_scale,
            qkv_bound: &case.qkv_bound,
            gate_bound: &case.gate_bound,
            rht: &case.rht,
        }
    }

    generated_entry!(gated_delta_project, this => this.elements());
}

/// The recurrent output projection: `attention_output` over the gated rows
/// [M, NV, W] the state entries publish, plus the residual.
#[derive(Clone)]
pub(crate) struct RecurrentOutputTuning {
    pub output: Element,
    pub activation: Element,
    pub shape: RecurrentShape,
    /// Static `RHT` mode fused into `attention_output` (`0` = none).
    pub rht: u64,
}

pub(crate) struct RecurrentOutputCase {
    hidden: Tensor,
    inject: Tensor,
    gated: Tensor,
    output: Tensor,
    scale: Tensor,
    bound: Tensor,
    rht: Tensor,
}

impl RecurrentOutputTuning {
    fn elements(&self) -> attention_output::Elements {
        attention_output::Elements {
            OW: self.output,
            A: self.activation,
        }
    }
}

impl EntryTuning for RecurrentOutputTuning {
    type Entry = attention_output::Entry;
    type Case = RecurrentOutputCase;

    fn launches(&self) -> usize {
        self.shape.scopes.len()
    }

    fn bindings(&self) -> String {
        format!("OW={},A={}", self.output.name(), self.activation.name())
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (hidden, columns) =
            projection_shape(inputs, &self.shape.scopes, WeightKind::RecurrentOutput)?;
        if columns != self.shape.value_heads * self.shape.value_width {
            return Err("the recurrent output projection disagrees with the binding".into());
        }
        let (streams, inject) = inputs.join(&self.shape.scopes)?;
        let mut statics = vec![
            ("D", hidden),
            ("SN", streams),
            ("IN", inject),
            ("Q", self.shape.value_heads),
            ("W", self.shape.value_width),
            (
                "OS",
                scale_extent(inputs, &self.shape.scopes, WeightKind::RecurrentOutput)?,
            ),
        ];
        statics.extend(packing_statics(
            inputs,
            &self.shape.scopes,
            &[("OB", Some(WeightKind::RecurrentOutput))],
        )?);
        statics.push(("RHT", self.rht));
        Ok(statics)
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Dense {
            rows: statics.get("D").copied().unwrap_or(1).max(1),
            cols: self.shape.value_heads * self.shape.value_width,
            groups: 1,
            weights: vec![self.output],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        row_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let (streams, inject) = inputs.join(&self.shape.scopes)?;
        TuningInputs::rotation_scopes(&self.shape.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let output = inputs.weight(scope, WeightKind::RecurrentOutput)?;
                let hidden = output.extents()[0];
                let seed = 2 * index as u64;
                Ok(RecurrentOutputCase {
                    hidden: inputs.activation(
                        Element::f32(),
                        &[point.rows, streams * hidden],
                        seed + 1,
                    )?,
                    inject: inputs.activation(Element::f32(), &[point.rows, inject], seed + 3)?,
                    gated: inputs.activation(
                        self.activation,
                        &[point.rows, self.shape.value_heads, self.shape.value_width],
                        seed + 2,
                    )?,
                    scale: inputs
                        .unit_scale(inputs.scale_extent(scope, WeightKind::RecurrentOutput)?)?,
                    bound: inputs.bound(scope, WeightKind::RecurrentOutput)?,
                    rht: Tensor::from_host(inputs.charges, Element::i32(), &[0, self.rht], &[])
                        .map_err(|error| error.to_string())?,
                    output,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> attention_output::Args<'a> {
        attention_output::Args {
            hidden: &case.hidden,
            inject: &case.inject,
            gated: &case.gated,
            output_weight: &case.output,
            unrounded: 0,
            output_scale: &case.scale,
            output_bound: &case.bound,
            rht: &case.rht,
        }
    }

    generated_entry!(attention_output, this => this.elements());
}

/// What both state entries tune over: the gated delta advance of one
/// request's rows from the bank it reads to the bank it publishes, and the
/// gating of its outputs.
#[derive(Clone)]
pub(crate) struct RecurrentState {
    pub recurrent_norm: Element,
    pub activation: Element,
    pub shape: RecurrentShape,
    pub epsilon: f32,
}

/// `gated_delta_step`, for row classes below [`CHUNKED_ROWS`]. Its
/// parameters are mappings: every configuration is bit-exact.
#[derive(Clone)]
pub(crate) struct RecurrentStepTuning(pub RecurrentState);

/// `gated_delta_chunk`, for row classes of [`CHUNKED_ROWS`] and more.
#[derive(Clone)]
pub(crate) struct RecurrentChunkTuning(pub RecurrentState);

/// One request slot's tables for a case of `rows` rows: it reads bank 1 with
/// no tape rows and publishes to the case's published bank after every row.
pub(crate) struct SlotTables {
    segments: Tensor,
    stop: Tensor,
    previous_bank: Tensor,
    previous_tape: Tensor,
    following_bank: Tensor,
}

impl SlotTables {
    fn new(inputs: &mut TuningInputs<'_, '_>, rows: u64) -> Result<Self, BuildError> {
        let tables = inputs.batch(rows, 0, &[Vec::new()], 0)?;
        let slots = tables.actual_slots;
        let segments = tables.segments[..=slots]
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let stop = tables.segments[..slots]
            .iter()
            .map(|[start, end]| end - start)
            .collect::<Vec<_>>();
        let banks = slots as u64;
        Ok(Self {
            segments: inputs.i32s(&[banks + 1, 2], &segments)?,
            stop: inputs.i32s(&[banks], &stop)?,
            previous_bank: inputs.i32s(&[banks], &tables.bank[..slots])?,
            previous_tape: inputs.i32s(&[banks], &vec![0; slots])?,
            following_bank: inputs.i32s(&[banks], &tables.following_bank[..slots])?,
        })
    }
}

/// A tuning arena's window banks of pseudo-random activations.
fn window_state(
    inputs: &mut TuningInputs<'_, '_>,
    shape: &RecurrentShape,
    activation: Element,
    seed: u64,
) -> Result<CaseState, BuildError> {
    let window = inputs.activation(
        activation,
        &[
            TUNING_BANKS,
            shape.convolution_width - 1 + TUNING_TAPE_ROWS,
            shape.channels(),
        ],
        seed,
    )?;
    inputs.slab_state(window, TUNING_BANKS, PUBLISHED_BANK..PUBLISHED_BANK + 1)
}

/// A tuning arena's delta and tape banks of pseudo-random state (seeds
/// `seed + 3` and `seed + 4`), its tape rows recording the shape's decay
/// factors.
fn delta_tape_states(
    inputs: &mut TuningInputs<'_, '_>,
    shape: &RecurrentShape,
    seed: u64,
) -> Result<(CaseState, CaseState), BuildError> {
    let delta = inputs.activation(
        Element::f32(),
        &[TUNING_BANKS, shape.value_heads, shape.value_width, shape.width],
        seed + 3,
    )?;
    let tape = inputs.activation(
        Element::f32(),
        &[
            TUNING_BANKS,
            TUNING_TAPE_ROWS,
            shape.householder_steps
                * (shape.value_heads * shape.value_width + shape.key_heads * shape.width)
                + shape.value_heads * shape.decay_width,
        ],
        seed + 4,
    )?;
    let published = PUBLISHED_BANK..PUBLISHED_BANK + 1;
    Ok((
        inputs.slab_state(delta, TUNING_BANKS, published.clone())?,
        inputs.slab_state(tape, TUNING_BANKS, published)?,
    ))
}

/// One argument set of either state entry; they share one contract.
pub(crate) struct RecurrentStateCase {
    projection: Tensor,
    convolution: Tensor,
    rate: Tensor,
    time_bias: Tensor,
    recurrent_norm: Tensor,
    tables: SlotTables,
    window: CaseState,
    delta: CaseState,
    tape: CaseState,
    slab_banks: u32,
    norm_epsilon: f32,
    epsilon: f32,
    codes: RecurrentCodes,
}

/// The model's per-layer recurrent codes a state entry takes.
#[derive(Clone, Copy)]
struct RecurrentCodes {
    /// Whether the q/k heads map to value heads in groups.
    grouped: bool,
    gate_function: i32,
    /// The q/k L2-norm epsilon, as the layer states it.
    key_norm_epsilon: f32,
}

/// Tape rows of a tuning case's banks: one, the least a store holds. Cases
/// publish after every row (stop = rows), so the tape is never written and
/// its size does not change the cost.
const TUNING_TAPE_ROWS: u64 = 1;

impl RecurrentState {
    fn bindings(&self) -> String {
        format!(
            "RN={},A={}",
            self.recurrent_norm.name(),
            self.activation.name()
        )
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<RecurrentStateCase>, BuildError> {
        let codes = self.codes(inputs)?;
        TuningInputs::rotation_scopes(&self.shape.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| self.case(inputs, scope, point.rows, 4 * index as u64, codes))
            .collect()
    }

    fn codes(&self, inputs: &TuningInputs<'_, '_>) -> Result<RecurrentCodes, String> {
        match inputs.operator(&self.shape.scopes)? {
            Operator::GatedDelta(delta) => Ok(RecurrentCodes {
                grouped: matches!(delta.head_mapping, RecurrentHeadMapping::Grouped),
                gate_function: gated_delta::AdmittedGateFunction::admit(delta.output_gate.function)
                    .map_err(|error| error.to_string())?
                    .code(),
                key_norm_epsilon: delta.key_norm_epsilon as f32,
            }),
            other => Err(format!("a {} layer has no recurrent mixer", other.name())),
        }
    }

    fn case(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        scope: WeightScope,
        rows: u64,
        seed: u64,
        codes: RecurrentCodes,
    ) -> Result<RecurrentStateCase, BuildError> {
        let shape = &self.shape;
        let tables = SlotTables::new(inputs, rows)?;
        let window = window_state(inputs, shape, self.activation, seed + 2)?;
        let (delta, tape) = delta_tape_states(inputs, shape, seed)?;
        Ok(RecurrentStateCase {
            projection: inputs.activation(
                self.activation,
                &[rows, shape.projection_width()],
                seed + 1,
            )?,
            convolution: inputs.weight(scope, WeightKind::RecurrentConvolution)?,
            rate: inputs.weight(scope, WeightKind::RecurrentDecay)?,
            time_bias: inputs.weight(scope, WeightKind::RecurrentTimeBias)?,
            recurrent_norm: inputs.weight(scope, WeightKind::RecurrentNorm)?,
            tables,
            window,
            delta,
            tape,
            slab_banks: TUNING_BANKS as u32,
            norm_epsilon: codes.key_norm_epsilon,
            epsilon: self.epsilon,
            codes,
        })
    }
}

/// The two state entries differ only in the rows they serve; they share one
/// contract and argument set.
macro_rules! state_entry {
    ($tuning:ident, $module:ident, $serves:expr) => {
        impl EntryTuning for $tuning {
            type Entry = $module::Entry;
            type Case = RecurrentStateCase;

            fn launches(&self) -> usize {
                self.0.shape.scopes.len()
            }

            fn bindings(&self) -> String {
                self.0.bindings()
            }

            fn statics(
                &self,
                _inputs: &ModelInputs<'_>,
            ) -> Result<Vec<(&'static str, u64)>, String> {
                Ok(self.0.shape.state_statics())
            }

            fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
                UnitWork::MatrixState {
                    heads: self.0.shape.value_heads,
                    state_rows: self.0.shape.width,
                    state_cols: self.0.shape.width,
                    projection_width: self.0.shape.projection_width(),
                }
            }

            fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
                served_row_points(limits, $serves)
            }

            fn rotation(
                &self,
                inputs: &mut TuningInputs<'_, '_>,
                point: &PointShape,
            ) -> Result<Vec<Self::Case>, BuildError> {
                self.0.rotation(inputs, point)
            }

            fn args<'a>(case: &'a mut Self::Case) -> $module::Args<'a> {
                $module::Args {
                    projection: &case.projection,
                    convolution: &case.convolution,
                    rate: &case.rate,
                    time_bias: &case.time_bias,
                    recurrent_norm: &case.recurrent_norm,
                    segments: &case.tables.segments,
                    stop: &case.tables.stop,
                    previous_bank: &case.tables.previous_bank,
                    previous_tape: &case.tables.previous_tape,
                    following_bank: &case.tables.following_bank,
                    window: case.window.tensor_mut(),
                    delta: case.delta.tensor_mut(),
                    tape: case.tape.tensor_mut(),
                    slab_banks: case.slab_banks,
                    norm_epsilon: case.norm_epsilon,
                    epsilon: case.epsilon,
                    grouped: case.codes.grouped,
                    gate_function: case.codes.gate_function,
                }
            }

            fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
                vec![
                    ("window", &case.window),
                    ("delta", &case.delta),
                    ("tape", &case.tape),
                ]
            }

            generated_entry!($module, this => $module::Elements {
                RN: this.0.recurrent_norm,
                A: this.0.activation,
            });
        }
    };
}

state_entry!(RecurrentStepTuning, gated_delta_step, |rows| rows
    < CHUNKED_ROWS);
state_entry!(RecurrentChunkTuning, gated_delta_chunk, |rows| rows
    >= CHUNKED_ROWS);

/// `gated_delta_project_convolved`, the convolved step form's projection,
/// for row classes below [`CHUNKED_ROWS`]: `gated_delta_project`'s
/// parameters, and the windows its launch publishes.
#[derive(Clone)]
pub(crate) struct RecurrentProjectConvolvedTuning(pub RecurrentProjectTuning);

pub(crate) struct RecurrentProjectConvolvedCase {
    project: RecurrentProjectCase,
    convolution: Tensor,
    tables: SlotTables,
    window: CaseState,
    slab_banks: u32,
}

impl EntryTuning for RecurrentProjectConvolvedTuning {
    type Entry = gated_delta_project_convolved::Entry;
    type Case = RecurrentProjectConvolvedCase;

    fn launches(&self) -> usize {
        self.0.shape.scopes.len()
    }

    fn bindings(&self) -> String {
        self.0.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let scopes = &self.0.shape.scopes;
        let mut statics = self.0.shape.projection_statics(inputs, self.0.pre_normed)?;
        statics.push(("C", self.0.shape.convolution_width));
        statics.extend(scale_statics(
            inputs,
            scopes,
            &[
                ("QS", Some(WeightKind::RecurrentQueryKeyValue)),
                ("ZS", Some(WeightKind::RecurrentGate)),
            ],
        )?);
        statics.extend([("RHT", self.0.rht.0), ("RHT_MASK", self.0.rht.1)]);
        Ok(statics)
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        self.0.unit_work(statics)
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        served_row_points(limits, |rows| rows < CHUNKED_ROWS)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let shape = &self.0.shape;
        let projections = self.0.rotation(inputs, point)?;
        TuningInputs::rotation_scopes(&shape.scopes, point)
            .into_iter()
            .zip(projections)
            .enumerate()
            .map(|(index, (scope, project))| {
                Ok(RecurrentProjectConvolvedCase {
                    project,
                    convolution: inputs.weight(scope, WeightKind::RecurrentConvolution)?,
                    tables: SlotTables::new(inputs, point.rows)?,
                    window: window_state(inputs, shape, self.0.activation, 4 * index as u64 + 2)?,
                    slab_banks: TUNING_BANKS as u32,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> gated_delta_project_convolved::Args<'a> {
        gated_delta_project_convolved::Args {
            hidden: &case.project.hidden,
            input_norm: &case.project.norm,
            qkv_weight: &case.project.qkv,
            gate_weight: &case.project.gate,
            alpha_weight: &case.project.alpha,
            beta_weight: &case.project.beta,
            convolution: &case.convolution,
            segments: &case.tables.segments,
            stop: &case.tables.stop,
            previous_bank: &case.tables.previous_bank,
            previous_tape: &case.tables.previous_tape,
            following_bank: &case.tables.following_bank,
            window: case.window.tensor_mut(),
            epsilon: case.project.epsilon,
            qkv_scale: &case.project.qkv_scale,
            gate_scale: &case.project.gate_scale,
            rht: &case.project.rht,
            slab_banks: case.slab_banks,
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        vec![("window", &case.window)]
    }

    generated_entry!(gated_delta_project_convolved, this => gated_delta_project_convolved::Elements {
        NW: this.0.norm,
        QW: this.0.qkv,
        GW: this.0.gate,
        AW: this.0.alpha,
        BW: this.0.beta,
        A: this.0.activation,
    });
}

/// `gated_delta_step_convolved`, the convolved step form's state advance,
/// for row classes below [`CHUNKED_ROWS`]. Its parameters are mappings:
/// every configuration is bit-exact.
#[derive(Clone)]
pub(crate) struct RecurrentStepConvolvedTuning(pub RecurrentState);

pub(crate) struct RecurrentStepConvolvedCase {
    projection: Tensor,
    convolved: Tensor,
    rate: Tensor,
    time_bias: Tensor,
    recurrent_norm: Tensor,
    tables: SlotTables,
    delta: CaseState,
    tape: CaseState,
    slab_banks: u32,
    norm_epsilon: f32,
    epsilon: f32,
    codes: RecurrentCodes,
}

impl EntryTuning for RecurrentStepConvolvedTuning {
    type Entry = gated_delta_step_convolved::Entry;
    type Case = RecurrentStepConvolvedCase;

    fn launches(&self) -> usize {
        self.0.shape.scopes.len()
    }

    fn bindings(&self) -> String {
        self.0.bindings()
    }

    fn statics(&self, _inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = &self.0.shape;
        Ok(vec![
            ("NK", shape.key_heads),
            ("NV", shape.value_heads),
            ("W", shape.width),
        ])
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::MatrixState {
            heads: self.0.shape.value_heads,
            state_rows: self.0.shape.width,
            state_cols: self.0.shape.width,
            projection_width: self.0.shape.projection_width(),
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        served_row_points(limits, |rows| rows < CHUNKED_ROWS)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let state = &self.0;
        let shape = &state.shape;
        let codes = state.codes(inputs)?;
        TuningInputs::rotation_scopes(&shape.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let seed = 4 * index as u64;
                let (delta, tape) = delta_tape_states(inputs, shape, seed)?;
                Ok(RecurrentStepConvolvedCase {
                    projection: inputs.activation(
                        state.activation,
                        &[point.rows, shape.projection_width()],
                        seed + 1,
                    )?,
                    convolved: inputs.activation(
                        Element::f32(),
                        &[point.rows, shape.channels()],
                        seed + 2,
                    )?,
                    rate: inputs.weight(scope, WeightKind::RecurrentDecay)?,
                    time_bias: inputs.weight(scope, WeightKind::RecurrentTimeBias)?,
                    recurrent_norm: inputs.weight(scope, WeightKind::RecurrentNorm)?,
                    tables: SlotTables::new(inputs, point.rows)?,
                    delta,
                    tape,
                    slab_banks: TUNING_BANKS as u32,
                    norm_epsilon: codes.key_norm_epsilon,
                    epsilon: state.epsilon,
                    codes,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> gated_delta_step_convolved::Args<'a> {
        gated_delta_step_convolved::Args {
            projection: &case.projection,
            convolved: &case.convolved,
            rate: &case.rate,
            time_bias: &case.time_bias,
            recurrent_norm: &case.recurrent_norm,
            segments: &case.tables.segments,
            stop: &case.tables.stop,
            previous_bank: &case.tables.previous_bank,
            previous_tape: &case.tables.previous_tape,
            following_bank: &case.tables.following_bank,
            delta: case.delta.tensor_mut(),
            tape: case.tape.tensor_mut(),
            slab_banks: case.slab_banks,
            norm_epsilon: case.norm_epsilon,
            epsilon: case.epsilon,
            grouped: case.codes.grouped,
            gate_function: case.codes.gate_function,
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        vec![("delta", &case.delta), ("tape", &case.tape)]
    }

    generated_entry!(gated_delta_step_convolved, this => gated_delta_step_convolved::Elements {
        RN: this.0.recurrent_norm,
        A: this.0.activation,
    });
}

/// The projection segments of a Kimi Delta Attention layer, in
/// `attention_project`'s order: q | k | v (query), the gate's down product
/// (gate), the decay's down product (key) and beta (value).
const KIMI_SEGMENTS: [WeightKind; 4] = [
    WeightKind::RecurrentQueryKeyValue,
    WeightKind::RecurrentGate,
    WeightKind::RecurrentAlpha,
    WeightKind::RecurrentBeta,
];

/// `attention_project` as a Kimi Delta Attention layer's projection: RMS
/// prologue, then q | k | v, the gate's and decay's down products and beta,
/// each with its accumulator scale.
#[derive(Clone)]
pub(crate) struct KimiProjectTuning {
    pub norm: Element,
    pub qkv: Element,
    pub gate: Element,
    pub alpha: Element,
    pub beta: Element,
    pub activation: Element,
    /// The gate's and decay's ranks (`RecurrentForm::PerChannel`).
    pub ranks: [u64; 2],
    pub shape: RecurrentShape,
    pub epsilon: f32,
}

pub(crate) struct KimiProjectCase {
    hidden: Tensor,
    input_norm: Tensor,
    /// The segments' weights, scales and packing bounds, in
    /// [`KIMI_SEGMENTS`]'s order, plus an empty weight for unused segments 4..5.
    weights: [Tensor; 4],
    empty: Tensor,
    scales: [Tensor; 4],
    bounds: [Tensor; 6],
    rht: Tensor,
    epsilon: f32,
}

impl KimiProjectTuning {
    fn elements(&self) -> attention_project::Elements {
        attention_project::Elements {
            NW: self.norm,
            QW: self.qkv,
            GW: self.gate,
            KW: self.alpha,
            VW: self.beta,
            IQW: self.qkv,
            IKW: self.qkv,
            A: self.activation,
            Y: self.activation,
            IY: self.activation,
        }
    }
}

impl EntryTuning for KimiProjectTuning {
    type Entry = attention_project::Entry;
    type Case = KimiProjectCase;

    fn launches(&self) -> usize {
        self.shape.scopes.len()
    }

    fn bindings(&self) -> String {
        format!(
            "NW={},QW={},GW={},KW={},VW={},A={}",
            self.norm.name(),
            self.qkv.name(),
            self.gate.name(),
            self.alpha.name(),
            self.beta.name(),
            self.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let scopes = &self.shape.scopes;
        let [qkv, gate, alpha, beta] =
            KIMI_SEGMENTS.map(|kind| projection_shape(inputs, scopes, kind));
        let ((channels, hidden), (gate_rows, _), (alpha_rows, _), (heads, _)) =
            (qkv?, gate?, alpha?, beta?);
        let [gate_rank, alpha_rank] = self.ranks;
        if (channels, gate_rows, alpha_rows, heads)
            != (self.shape.channels(), gate_rank, alpha_rank, self.shape.value_heads)
        {
            return Err("the recurrent projection disagrees with the binding".into());
        }
        let (parts, norm) = inputs.input_form(scopes, hidden)?;
        let mut statics = vec![
            ("D", hidden),
            ("Q", channels),
            ("GR", gate_rank),
            ("K", alpha_rank),
            ("V", heads),
            ("IQ", 0),
            ("IK", 0),
            ("PT", parts),
            ("NM", norm),
        ];
        let [query, gate, key, value] = KIMI_SEGMENTS.map(Some);
        statics.extend(scale_statics(
            inputs,
            scopes,
            &[("QS", query), ("GS", gate), ("KS", key), ("VS", value)],
        )?);
        statics.extend(packing_statics(
            inputs,
            scopes,
            &[
                ("QB", query),
                ("GB", gate),
                ("KB", key),
                ("VB", value),
                ("IQB", None),
                ("IKB", None),
            ],
        )?);
        statics.push(("RHT", 0));
        Ok(statics)
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        let k = statics.get("D").copied().unwrap_or(1).max(1);
        UnitWork::Segments {
            k,
            g: 1,
            segments: vec![
                (self.shape.channels(), self.qkv),
                (self.ranks[0], self.gate),
                (self.ranks[1], self.alpha),
                (self.shape.value_heads, self.beta),
            ],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        row_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        TuningInputs::rotation_scopes(&self.shape.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let [qkv, gate, alpha, beta] = KIMI_SEGMENTS;
                let weights = [
                    inputs.weight(scope, qkv)?,
                    inputs.weight(scope, gate)?,
                    inputs.weight(scope, alpha)?,
                    inputs.weight(scope, beta)?,
                ];
                let empty = weights[0]
                    .slice_leading(0, 0)
                    .map_err(|error| error.to_string())?;
                let hidden = weights[0].extents()[1];
                let (parts, norm) = inputs.input_form(&self.shape.scopes, hidden)?;
                Ok(KimiProjectCase {
                    hidden: inputs.activation(
                        Element::f32(),
                        &[point.rows, parts * hidden],
                        index as u64 + 1,
                    )?,
                    input_norm: inputs.input_norm(scope, WeightKind::InputNorm, self.norm, norm)?,
                    weights,
                    empty,
                    scales: segment_scales(inputs, scope, KIMI_SEGMENTS.map(Some))?,
                    bounds: segment_bounds(
                        inputs,
                        scope,
                        [
                            Some(KIMI_SEGMENTS[0]),
                            Some(KIMI_SEGMENTS[1]),
                            Some(KIMI_SEGMENTS[2]),
                            Some(KIMI_SEGMENTS[3]),
                            None,
                            None,
                        ],
                    )?,
                    rht: Tensor::from_host(inputs.charges, Element::i32(), &[0, 0], &[])
                        .map_err(|error| error.to_string())?,
                    epsilon: self.epsilon,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> attention_project::Args<'a> {
        attention_project::Args {
            hidden: &case.hidden,
            input_norm: &case.input_norm,
            query_weight: &case.weights[0],
            gate_weight: &case.weights[1],
            key_weight: &case.weights[2],
            value_weight: &case.weights[3],
            indexer_query_weight: &case.empty,
            indexer_key_weight: &case.empty,
            epsilon: case.epsilon,
            project_mode: 0,
            query_scale: &case.scales[0],
            gate_scale: &case.scales[1],
            key_scale: &case.scales[2],
            value_scale: &case.scales[3],
            query_bound: &case.bounds[0],
            gate_bound: &case.bounds[1],
            key_bound: &case.bounds[2],
            value_bound: &case.bounds[3],
            indexer_query_bound: &case.bounds[4],
            indexer_key_bound: &case.bounds[5],
            rht: &case.rht,
        }
    }

    generated_entry!(attention_project, this => this.elements());
}

/// What both Kimi Delta Attention state entries tune over: `RecurrentState`'s
/// advance with one decay per key channel.
#[derive(Clone)]
pub(crate) struct KimiState(pub RecurrentState);

/// `kimi_delta_step`, for row classes below [`CHUNKED_ROWS`].
#[derive(Clone)]
pub(crate) struct KimiStepTuning(pub KimiState);

/// `kimi_delta_chunk`, for row classes of [`CHUNKED_ROWS`] and more.
#[derive(Clone)]
pub(crate) struct KimiChunkTuning(pub KimiState);

/// One argument set of either Kimi Delta Attention state entry.
pub(crate) struct KimiStateCase {
    projection: Tensor,
    beta: Tensor,
    gate: Tensor,
    decay: Tensor,
    convolution: Tensor,
    rate: Tensor,
    time_bias: Tensor,
    recurrent_norm: Tensor,
    tables: SlotTables,
    window: CaseState,
    delta: CaseState,
    tape: CaseState,
    slab_banks: u32,
    epsilon: f32,
    codes: KimiCodes,
}

/// The model's per-layer Kimi Delta Attention codes a state entry takes.
#[derive(Clone, Copy)]
struct KimiCodes {
    recurrent: RecurrentCodes,
    /// The bounded decay's lower bound.
    decay_lower: f32,
}

impl KimiState {
    fn codes(&self, inputs: &TuningInputs<'_, '_>) -> Result<KimiCodes, String> {
        let recurrent = self.0.codes(inputs)?;
        let Operator::GatedDelta(delta) = inputs.operator(&self.0.shape.scopes)? else {
            unreachable!("the recurrent codes are a gated delta layer's")
        };
        let decay_lower = gated_delta::admit(delta, delta.norm.epsilon)
            .map_err(|error| error.to_string())?
            .decay_lower()
            .expect("a Kimi Delta Attention case's layers have the per-channel decay");
        Ok(KimiCodes {
            recurrent,
            decay_lower,
        })
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<KimiStateCase>, BuildError> {
        let codes = self.codes(inputs)?;
        TuningInputs::rotation_scopes(&self.0.shape.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| self.case(inputs, scope, point.rows, 8 * index as u64, codes))
            .collect()
    }

    fn case(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        scope: WeightScope,
        rows: u64,
        seed: u64,
        codes: KimiCodes,
    ) -> Result<KimiStateCase, BuildError> {
        let state = &self.0;
        let shape = &state.shape;
        let inner = shape.value_heads * shape.width;
        let tables = SlotTables::new(inputs, rows)?;
        let window = window_state(inputs, shape, state.activation, seed + 2)?;
        let (delta, tape) = delta_tape_states(inputs, shape, seed)?;
        Ok(KimiStateCase {
            projection: inputs.activation(state.activation, &[rows, shape.channels()], seed + 1)?,
            beta: inputs.activation(state.activation, &[rows, shape.value_heads], seed + 5)?,
            gate: inputs.activation(state.activation, &[rows, inner], seed + 6)?,
            decay: inputs.activation(state.activation, &[rows, inner], seed + 7)?,
            convolution: inputs.weight(scope, WeightKind::RecurrentConvolution)?,
            rate: inputs.weight(scope, WeightKind::RecurrentDecay)?,
            time_bias: inputs.weight(scope, WeightKind::RecurrentTimeBias)?,
            recurrent_norm: inputs.weight(scope, WeightKind::RecurrentNorm)?,
            tables,
            window,
            delta,
            tape,
            slab_banks: TUNING_BANKS as u32,
            epsilon: state.epsilon,
            codes,
        })
    }
}

/// The two Kimi Delta Attention state entries differ only in the rows they
/// serve; they share one contract and argument set.
macro_rules! kimi_state_entry {
    ($tuning:ident, $module:ident, $serves:expr) => {
        impl EntryTuning for $tuning {
            type Entry = $module::Entry;
            type Case = KimiStateCase;

            fn launches(&self) -> usize {
                self.0.0.shape.scopes.len()
            }

            fn bindings(&self) -> String {
                self.0.0.bindings()
            }

            fn statics(
                &self,
                _inputs: &ModelInputs<'_>,
            ) -> Result<Vec<(&'static str, u64)>, String> {
                Ok(self.0.0.shape.state_statics())
            }

            fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
                UnitWork::MatrixState {
                    heads: self.0.0.shape.value_heads,
                    state_rows: self.0.0.shape.width,
                    state_cols: self.0.0.shape.width,
                    projection_width: self.0.0.shape.channels(),
                }
            }

            fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
                served_row_points(limits, $serves)
            }

            fn rotation(
                &self,
                inputs: &mut TuningInputs<'_, '_>,
                point: &PointShape,
            ) -> Result<Vec<Self::Case>, BuildError> {
                self.0.rotation(inputs, point)
            }

            fn args<'a>(case: &'a mut Self::Case) -> $module::Args<'a> {
                $module::Args {
                    projection: &case.projection,
                    beta: &case.beta,
                    gate: &case.gate,
                    decay: &case.decay,
                    convolution: &case.convolution,
                    rate: &case.rate,
                    time_bias: &case.time_bias,
                    recurrent_norm: &case.recurrent_norm,
                    segments: &case.tables.segments,
                    stop: &case.tables.stop,
                    previous_bank: &case.tables.previous_bank,
                    previous_tape: &case.tables.previous_tape,
                    following_bank: &case.tables.following_bank,
                    window: case.window.tensor_mut(),
                    delta: case.delta.tensor_mut(),
                    tape: case.tape.tensor_mut(),
                    slab_banks: case.slab_banks,
                    norm_epsilon: case.codes.recurrent.key_norm_epsilon,
                    epsilon: case.epsilon,
                    decay_lower: case.codes.decay_lower,
                    grouped: case.codes.recurrent.grouped,
                    gate_function: case.codes.recurrent.gate_function,
                }
            }

            fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
                vec![
                    ("window", &case.window),
                    ("delta", &case.delta),
                    ("tape", &case.tape),
                ]
            }

            generated_entry!($module, this => $module::Elements {
                RN: this.0.0.recurrent_norm,
                A: this.0.0.activation,
            });
        }
    };
}

kimi_state_entry!(KimiStepTuning, kimi_delta_step, |rows| rows < CHUNKED_ROWS);
kimi_state_entry!(KimiChunkTuning, kimi_delta_chunk, |rows| rows >= CHUNKED_ROWS);

/// `delta_product_project`: RMS prologue, segmented qkv | z | alpha | beta
/// for Gated DeltaProduct (Mistral 5).
#[derive(Clone)]
pub(crate) struct DeltaProductProjectTuning(pub RecurrentProjectTuning);

pub(crate) struct DeltaProductProjectCase {
    base: RecurrentProjectCase,
    form: Tensor,
}

impl EntryTuning for DeltaProductProjectTuning {
    type Entry = delta_product_project::Entry;
    type Case = DeltaProductProjectCase;

    fn launches(&self) -> usize {
        self.0.shape.scopes.len()
    }

    fn bindings(&self) -> String {
        self.0.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let scopes = &self.0.shape.scopes;
        let mut statics = self.0.shape.delta_product_projection_statics(inputs)?;
        statics.extend(packing_statics(
            inputs,
            scopes,
            &[
                ("QB", Some(WeightKind::RecurrentQueryKeyValue)),
                ("ZB", Some(WeightKind::RecurrentGate)),
            ],
        )?);
        Ok(statics)
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        let shape = &self.0.shape;
        let k = statics.get("H").copied().unwrap_or(1).max(1);
        UnitWork::Segments {
            k,
            g: 1,
            segments: vec![
                (shape.channels(), self.0.qkv),
                (shape.value_heads * shape.value_width, self.0.gate),
                (shape.value_heads, self.0.alpha),
                (shape.householder_steps * shape.value_heads, self.0.beta),
            ],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        row_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let shape = &self.0.shape;
        let cases = self.0.rotation(inputs, point)?;
        cases
            .into_iter()
            .map(|base| {
                let form = inputs.i32s(&[0, shape.key_heads, shape.width, shape.householder_steps], &[])?;
                Ok(DeltaProductProjectCase { base, form })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> delta_product_project::Args<'a> {
        delta_product_project::Args {
            hidden: &case.base.hidden,
            input_norm: &case.base.norm,
            qkv_weight: &case.base.qkv,
            gate_weight: &case.base.gate,
            alpha_weight: &case.base.alpha,
            beta_weight: &case.base.beta,
            form: &case.form,
            epsilon: case.base.epsilon,
            qkv_bound: &case.base.qkv_bound,
            gate_bound: &case.base.gate_bound,
        }
    }

    generated_entry!(delta_product_project, this => delta_product_project::Elements {
        NW: this.0.norm,
        QW: this.0.qkv,
        GW: this.0.gate,
        AW: this.0.alpha,
        BW: this.0.beta,
        A: this.0.activation,
    });
}

/// Gated DeltaProduct state tuning (`delta_product_step` / `delta_product_chunk`).
#[derive(Clone)]
pub(crate) struct DeltaProductState {
    pub state: RecurrentState,
    pub decay_min: f32,
}

#[derive(Clone)]
pub(crate) struct DeltaProductStepTuning(pub DeltaProductState);

#[derive(Clone)]
pub(crate) struct DeltaProductChunkTuning(pub DeltaProductState);

pub(crate) struct DeltaProductStateCase {
    base: RecurrentStateCase,
    form: Tensor,
    decay_min: f32,
}

macro_rules! delta_product_state_entry {
    ($tuning:ident, $module:ident, $serves:expr) => {
        impl EntryTuning for $tuning {
            type Entry = $module::Entry;
            type Case = DeltaProductStateCase;

            fn launches(&self) -> usize {
                self.0.state.shape.scopes.len()
            }

            fn bindings(&self) -> String {
                self.0.state.bindings()
            }

            fn statics(
                &self,
                _inputs: &ModelInputs<'_>,
            ) -> Result<Vec<(&'static str, u64)>, String> {
                Ok(self.0.state.shape.delta_product_state_statics())
            }

            fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
                let shape = &self.0.state.shape;
                UnitWork::MatrixState {
                    heads: shape.value_heads,
                    state_rows: shape.value_width,
                    state_cols: shape.width,
                    projection_width: shape.projection_width(),
                }
            }

            fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
                served_row_points(limits, $serves)
            }

            fn rotation(
                &self,
                inputs: &mut TuningInputs<'_, '_>,
                point: &PointShape,
            ) -> Result<Vec<Self::Case>, BuildError> {
                let shape = &self.0.state.shape;
                let decay_min = self.0.decay_min;
                self.0
                    .state
                    .rotation(inputs, point)?
                    .into_iter()
                    .map(|base| {
                        let form = inputs.i32s(&[0, shape.key_heads, shape.householder_steps], &[])?;
                        Ok(DeltaProductStateCase { base, form, decay_min })
                    })
                    .collect()
            }

            fn args<'a>(case: &'a mut Self::Case) -> $module::Args<'a> {
                $module::Args {
                    projection: &case.base.projection,
                    convolution: &case.base.convolution,
                    rate: &case.base.rate,
                    time_bias: &case.base.time_bias,
                    recurrent_norm: &case.base.recurrent_norm,
                    segments: &case.base.tables.segments,
                    stop: &case.base.tables.stop,
                    previous_bank: &case.base.tables.previous_bank,
                    previous_tape: &case.base.tables.previous_tape,
                    following_bank: &case.base.tables.following_bank,
                    window: case.base.window.tensor_mut(),
                    delta: case.base.delta.tensor_mut(),
                    tape: case.base.tape.tensor_mut(),
                    form: &case.form,
                    norm_epsilon: case.base.norm_epsilon,
                    epsilon: case.base.epsilon,
                    decay_min: case.decay_min,
                    grouped: case.base.codes.grouped,
                    gate_function: case.base.codes.gate_function,
                    slab_banks: case.base.slab_banks,
                }
            }

            fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
                vec![
                    ("window", &case.base.window),
                    ("delta", &case.base.delta),
                    ("tape", &case.base.tape),
                ]
            }

            generated_entry!($module, this => $module::Elements {
                RN: this.0.state.recurrent_norm,
                A: this.0.state.activation,
            });
        }
    };
}

delta_product_state_entry!(DeltaProductStepTuning, delta_product_step, |rows| rows < CHUNKED_ROWS);
delta_product_state_entry!(DeltaProductChunkTuning, delta_product_chunk, |rows| rows >= CHUNKED_ROWS);

/// `delta_product_project_convolved`: convolved decode projection for Gated
/// DeltaProduct, for row classes below [`CHUNKED_ROWS`].
#[derive(Clone)]
pub(crate) struct DeltaProductProjectConvolvedTuning(pub RecurrentProjectTuning);

pub(crate) struct DeltaProductProjectConvolvedCase {
    project: RecurrentProjectCase,
    convolution: Tensor,
    tables: SlotTables,
    window: CaseState,
    form: Tensor,
    slab_banks: u32,
}

impl EntryTuning for DeltaProductProjectConvolvedTuning {
    type Entry = delta_product_project_convolved::Entry;
    type Case = DeltaProductProjectConvolvedCase;

    fn launches(&self) -> usize {
        self.0.shape.scopes.len()
    }

    fn bindings(&self) -> String {
        self.0.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let mut statics = self.0.shape.delta_product_projection_statics(inputs)?;
        statics.push(("C", self.0.shape.convolution_width));
        Ok(statics)
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        DeltaProductProjectTuning(self.0.clone()).unit_work(statics)
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        served_row_points(limits, |rows| rows < CHUNKED_ROWS)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let shape = &self.0.shape;
        let projections = self.0.rotation(inputs, point)?;
        TuningInputs::rotation_scopes(&shape.scopes, point)
            .into_iter()
            .zip(projections)
            .enumerate()
            .map(|(index, (scope, project))| {
                Ok(DeltaProductProjectConvolvedCase {
                    project,
                    convolution: inputs.weight(scope, WeightKind::RecurrentConvolution)?,
                    tables: SlotTables::new(inputs, point.rows)?,
                    window: window_state(inputs, shape, self.0.activation, 4 * index as u64 + 2)?,
                    form: inputs.i32s(&[0, shape.key_heads, shape.width, shape.householder_steps], &[])?,
                    slab_banks: TUNING_BANKS as u32,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> delta_product_project_convolved::Args<'a> {
        delta_product_project_convolved::Args {
            hidden: &case.project.hidden,
            input_norm: &case.project.norm,
            qkv_weight: &case.project.qkv,
            gate_weight: &case.project.gate,
            alpha_weight: &case.project.alpha,
            beta_weight: &case.project.beta,
            convolution: &case.convolution,
            segments: &case.tables.segments,
            stop: &case.tables.stop,
            previous_bank: &case.tables.previous_bank,
            previous_tape: &case.tables.previous_tape,
            following_bank: &case.tables.following_bank,
            window: case.window.tensor_mut(),
            form: &case.form,
            epsilon: case.project.epsilon,
            slab_banks: case.slab_banks,
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        vec![("window", &case.window)]
    }

    generated_entry!(delta_product_project_convolved, this => delta_product_project_convolved::Elements {
        NW: this.0.norm,
        QW: this.0.qkv,
        GW: this.0.gate,
        AW: this.0.alpha,
        BW: this.0.beta,
        A: this.0.activation,
    });
}

/// `delta_product_step_convolved`: convolved decode state advance for Gated
/// DeltaProduct, for row classes below [`CHUNKED_ROWS`].
#[derive(Clone)]
pub(crate) struct DeltaProductStepConvolvedTuning(pub DeltaProductState);

pub(crate) struct DeltaProductStepConvolvedCase {
    projection: Tensor,
    convolved: Tensor,
    rate: Tensor,
    time_bias: Tensor,
    recurrent_norm: Tensor,
    tables: SlotTables,
    delta: CaseState,
    tape: CaseState,
    form: Tensor,
    slab_banks: u32,
    norm_epsilon: f32,
    epsilon: f32,
    decay_min: f32,
    codes: RecurrentCodes,
}

impl EntryTuning for DeltaProductStepConvolvedTuning {
    type Entry = delta_product_step_convolved::Entry;
    type Case = DeltaProductStepConvolvedCase;

    fn launches(&self) -> usize {
        self.0.state.shape.scopes.len()
    }

    fn bindings(&self) -> String {
        self.0.state.bindings()
    }

    fn statics(&self, _inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = &self.0.state.shape;
        Ok(vec![
            ("NK", shape.key_heads),
            ("NV", shape.value_heads),
            ("DK", shape.width),
            ("DV", shape.value_width),
            ("P", shape.householder_steps),
        ])
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        let shape = &self.0.state.shape;
        UnitWork::MatrixState {
            heads: shape.value_heads,
            state_rows: shape.value_width,
            state_cols: shape.width,
            projection_width: shape.projection_width(),
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        served_row_points(limits, |rows| rows < CHUNKED_ROWS)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let state = &self.0.state;
        let shape = &state.shape;
        let decay_min = self.0.decay_min;
        let codes = state.codes(inputs)?;
        TuningInputs::rotation_scopes(&shape.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let seed = 4 * index as u64;
                let (delta, tape) = delta_tape_states(inputs, shape, seed)?;
                Ok(DeltaProductStepConvolvedCase {
                    projection: inputs.activation(
                        state.activation,
                        &[point.rows, shape.projection_width()],
                        seed + 1,
                    )?,
                    convolved: inputs.activation(
                        Element::f32(),
                        &[point.rows, shape.channels()],
                        seed + 2,
                    )?,
                    rate: inputs.weight(scope, WeightKind::RecurrentDecay)?,
                    time_bias: inputs.weight(scope, WeightKind::RecurrentTimeBias)?,
                    recurrent_norm: inputs.weight(scope, WeightKind::RecurrentNorm)?,
                    tables: SlotTables::new(inputs, point.rows)?,
                    delta,
                    tape,
                    form: inputs.i32s(&[0, shape.key_heads, shape.householder_steps], &[])?,
                    slab_banks: TUNING_BANKS as u32,
                    norm_epsilon: codes.key_norm_epsilon,
                    epsilon: state.epsilon,
                    decay_min,
                    codes,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> delta_product_step_convolved::Args<'a> {
        delta_product_step_convolved::Args {
            projection: &case.projection,
            convolved: &case.convolved,
            rate: &case.rate,
            time_bias: &case.time_bias,
            recurrent_norm: &case.recurrent_norm,
            segments: &case.tables.segments,
            stop: &case.tables.stop,
            previous_bank: &case.tables.previous_bank,
            previous_tape: &case.tables.previous_tape,
            following_bank: &case.tables.following_bank,
            delta: case.delta.tensor_mut(),
            tape: case.tape.tensor_mut(),
            form: &case.form,
            norm_epsilon: case.norm_epsilon,
            epsilon: case.epsilon,
            decay_min: case.decay_min,
            grouped: case.codes.grouped,
            gate_function: case.codes.gate_function,
            slab_banks: case.slab_banks,
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        vec![("delta", &case.delta), ("tape", &case.tape)]
    }

    generated_entry!(delta_product_step_convolved, this => delta_product_step_convolved::Elements {
        RN: this.0.state.recurrent_norm,
        A: this.0.state.activation,
    });
}

