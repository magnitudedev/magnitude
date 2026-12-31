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
    let effective_basis = input_basis.filter(|_| any_trellis);
    if effective_basis.is_some() {
        match gate {
            Some(g) if g.element.is_trellis() != up.element.is_trellis() => {
                return Err(PlanError::Unsupported(
                    "mixed trellis and non-trellis dense FFN gate/up with input basis",
                ));
            }
            None if up.element.is_trellis() => {
                return Err(PlanError::Unsupported(
                    "plain dense FFN up projection with trellis weight and input basis",
                ));
            }
            _ => {}
        }
    }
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
        input_basis: effective_basis,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_family_contracts::{InputBasis, WeightDescriptor};

    fn weight_desc(name: &str, shape: [u64; 2]) -> WeightDescriptor {
        WeightDescriptor {
            name: name.to_owned(),
            shape: shape.to_vec(),
            transforms: Vec::new(),
        }
    }

    #[test]
    fn plain_dense_ffn_rejects_trellis_up_with_input_basis_but_allows_trellis_down_only() {
        let dense = DenseFfn {
            intermediate: 512,
            up: FeedForwardUp::Plain {
                up: weight_desc("blk.0.ffn_up.weight", [512, 256]),
                activation: ActivationFunction::ReluSquared,
                limit: None,
            },
            down: weight_desc("blk.0.ffn_down.weight", [256, 512]),
        };
        let bf16 = Element::dense(seismic::DType::BF16);
        let f32_el = Element::f32();
        let el4 = Element::named("el4p4@rows16").expect("el4p4@rows16");
        let basis = Some(InputBasis::Wht256);

        let err = binding(
            &dense,
            &OutputForm::Residual,
            false,
            basis,
            |_| Ok(f32_el),
            |kind| {
                Ok(ScalableWeight {
                    element: match kind {
                        WeightKind::DenseUp => el4,
                        _ => bf16,
                    },
                    scale: 0,
                    scale_rows: 0,
                })
            },
            bf16,
        )
        .unwrap_err();
        assert!(matches!(err, PlanError::Unsupported(_)));

        let ok = binding(
            &dense,
            &OutputForm::Residual,
            false,
            basis,
            |_| Ok(f32_el),
            |kind| {
                Ok(ScalableWeight {
                    element: match kind {
                        WeightKind::DenseDown => el4,
                        _ => bf16,
                    },
                    scale: 0,
                    scale_rows: 0,
                })
            },
            bf16,
        )
        .expect("plain dense FFN with non-trellis up and trellis down rotates down cleanly");
        assert!(!ok.rht_up());
        assert!(ok.rht_down());
        assert_eq!(ok.fused_rht_up(), 0);
        assert_eq!(ok.fused_rht_down(), 0);
        assert!(ok.needs_external_rht_down());
    }

    #[test]
    fn gated_dense_ffn_and_post_norm_fuse_static_rht_without_external_fwht() {
        use crate::SublayerTail;
        use magnitude_family_contracts::RmsNorm;

        let dense = DenseFfn {
            intermediate: 512,
            up: FeedForwardUp::Gated {
                gate: weight_desc("blk.0.ffn_gate.weight", [512, 256]),
                up: weight_desc("blk.0.ffn_up.weight", [512, 256]),
                activation: ActivationFunction::Silu,
                limit: None,
            },
            down: weight_desc("blk.0.ffn_down.weight", [256, 512]),
        };
        let bf16 = Element::dense(seismic::DType::BF16);
        let f32_el = Element::f32();
        let el4 = Element::named("el4p4@rows16").expect("el4p4@rows16");
        let fixed_rht = Some(InputBasis::Rht256 {
            seed: magnitude_kernels::constants::RHT_FIXED_SEED as u64,
        });
        let custom_rht = Some(InputBasis::Rht256 { seed: 42 });
        let post_norm = OutputForm::PostNorm(RmsNorm {
            weight: weight_desc("blk.0.post_ffw_norm.weight", [256, 1]),
            epsilon: 1e-6,
        });

        // PostNorm + universal fixed RHT256: both up (dense_expand) and down (project_rows) fuse RHT=1.
        let fused_post = binding(
            &dense,
            &post_norm,
            false,
            fixed_rht,
            |_| Ok(f32_el),
            |_| {
                Ok(ScalableWeight {
                    element: el4,
                    scale: 0,
                    scale_rows: 0,
                })
            },
            bf16,
        )
        .expect("PostNorm gated dense FFN with fixed RHT256");
        assert!(matches!(fused_post.tail, SublayerTail::PostNorm { .. }));
        assert_eq!(fused_post.fused_rht_up(), 1);
        assert_eq!(fused_post.fused_rht_down(), 1);
        assert!(!fused_post.needs_external_rht_up());
        assert!(!fused_post.needs_external_rht_down());

        // PostNorm + pure WHT256: fuses RHT=2 on both up and down.
        let fused_wht = binding(
            &dense,
            &post_norm,
            false,
            Some(InputBasis::Wht256),
            |_| Ok(f32_el),
            |_| {
                Ok(ScalableWeight {
                    element: el4,
                    scale: 0,
                    scale_rows: 0,
                })
            },
            bf16,
        )
        .expect("PostNorm gated dense FFN with WHT256");
        assert_eq!(fused_wht.fused_rht_up(), 2);
        assert_eq!(fused_wht.fused_rht_down(), 2);
        assert!(!fused_wht.needs_external_rht_up());
        assert!(!fused_wht.needs_external_rht_down());

        // Residual tail + fixed RHT256: up fuses into dense_expand (1), down stays external (dense_output).
        let residual = binding(
            &dense,
            &OutputForm::Residual,
            false,
            fixed_rht,
            |_| Ok(f32_el),
            |_| {
                Ok(ScalableWeight {
                    element: el4,
                    scale: 0,
                    scale_rows: 0,
                })
            },
            bf16,
        )
        .expect("Residual gated dense FFN with fixed RHT256");
        assert_eq!(residual.fused_rht_up(), 1);
        assert_eq!(residual.fused_rht_down(), 0);
        assert!(!residual.needs_external_rht_up());
        assert!(residual.needs_external_rht_down());

        // Custom-seed RHT256 cannot fuse statically: both fall back cleanly to external block_fwht_256.
        let custom = binding(
            &dense,
            &post_norm,
            false,
            custom_rht,
            |_| Ok(f32_el),
            |_| {
                Ok(ScalableWeight {
                    element: el4,
                    scale: 0,
                    scale_rows: 0,
                })
            },
            bf16,
        )
        .expect("PostNorm gated dense FFN with custom RHT256");
        assert_eq!(custom.fused_rht_up(), 0);
        assert_eq!(custom.fused_rht_down(), 0);
        assert!(custom.needs_external_rht_up());
        assert!(custom.needs_external_rht_down());
    }
}
