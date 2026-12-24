//! Dense feed-forward (`Operator::DenseFfn`): the gated forms
//! `dense_expand` computes, their activation codes, weight roles and program
//! binding.

pub(crate) mod graph;

use super::{PlanError, WeightPush, tail};
use crate::{DenseBinding, DenseScales, ScalableWeight};
use magnitude_family_contracts::{
    ActivationFunction, DenseFfn, FeedForwardUp, OutputForm, WeightKind,
};
use seismic::Element;

/// The activations `dense_expand` (gated) and `dense_up` (plain) compute.
pub(super) fn admit(dense: &DenseFfn) -> Result<(), PlanError> {
    match dense.up {
        FeedForwardUp::Gated {
            activation: ActivationFunction::Silu | ActivationFunction::GeluTanh,
            ..
        }
        | FeedForwardUp::Plain {
            activation:
                ActivationFunction::Silu
                | ActivationFunction::GeluTanh
                | ActivationFunction::ReluSquared,
            ..
        } => Ok(()),
        _ => Err(PlanError::Unsupported("feed-forward activation")),
    }
}

/// The feed-forward entries' `activation` code: 0 SiLU, 1 GELU-tanh,
/// 2 ReLU².
pub(crate) fn activation_code(function: ActivationFunction) -> i32 {
    match function {
        ActivationFunction::Silu => 0,
        ActivationFunction::GeluTanh => 1,
        ActivationFunction::ReluSquared => 2,
    }
}

/// The feed-forward entries' `activation` code for a [`FeedForwardUp`]:
/// 3 (SITU) when `GluLimit::Softcap` is active, a packed clamped-ReLU² code
/// (`magnitude_kernels::clamped_relu2_code`) when `FeedForwardUp::Plain` sets
/// a cap on `ReluSquared`, else [`activation_code`].
pub(crate) fn activation_code_for(up: &FeedForwardUp) -> i32 {
    if matches!(
        up.limit(),
        Some(magnitude_family_contracts::GluLimit::Softcap { .. })
    ) {
        3
    } else if let Some(cap) = up.plain_limit() {
        magnitude_kernels::clamped_relu2_code(cap.bf16_bits())
    } else {
        activation_code(up.activation())
    }
}

/// The weights the operator binds, in the order its entries consume them.
pub(super) fn weights<'a>(dense: &'a DenseFfn, push: &mut WeightPush<'_, 'a>) {
    if let Some(gate) = dense.up.gate() {
        push(WeightKind::DenseGate, gate);
    }
    push(WeightKind::DenseUp, dense.up.up());
    push(WeightKind::DenseDown, &dense.down);
}

/// Every numerical parameter of the operator a sealed graph holds apart from
/// its weights.
pub(super) fn shape_key(dense: &DenseFfn) -> String {
    format!(
        "dense {} {:?} {:?} {:?}",
        dense.intermediate,
        dense.up.activation(),
        dense.up.limit(),
        dense.up.plain_limit(),
    )
}

/// The program binding of a dense sublayer with `output`; `lookup` resolves
/// the planned element of a role in its scope, `scalable` that of a
/// projection its entries bind with an accumulator-scale port.
pub(super) fn binding(
    dense: &DenseFfn,
    output: &OutputForm,
    plain_input: bool,
    input_basis: Option<magnitude_family_contracts::InputBasis>,
    lookup: impl Fn(WeightKind) -> Result<Element, PlanError>,
    scalable: impl Fn(WeightKind) -> Result<ScalableWeight, PlanError>,
    activation: Element,
) -> Result<DenseBinding, PlanError> {
    let gate = dense
        .up
        .gate()
        .is_some()
        .then(|| scalable(WeightKind::DenseGate))
        .transpose()?;
    let (up, down) = (
        scalable(WeightKind::DenseUp)?,
        scalable(WeightKind::DenseDown)?,
    );
    let any_trellis = gate.is_some_and(|g| g.element.is_trellis())
        || up.element.is_trellis()
        || down.element.is_trellis();
    Ok(DenseBinding {
        features: dense.intermediate,
        function: activation_code_for(&dense.up),
        limit: dense.up.limit(),
        norm: lookup(WeightKind::InputNorm)?,
        gate: gate.map(|gate| gate.element),
        up: up.element,
        down: down.element,
        activation,
        tail: tail(output, &lookup)?,
        scales: DenseScales {
            gate: gate.map_or(0, |gate| gate.scale),
            up: up.scale,
            down: down.scale,
        },
        plain_input,
        input_basis: input_basis.filter(|_| any_trellis),
    })
}
