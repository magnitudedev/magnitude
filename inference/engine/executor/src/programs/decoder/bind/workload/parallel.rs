//! Dense and routed branches read the same residual. Keep the tail pending
//! until both outputs have been bound by the projected or live workload.
use super::*;
use crate::operators::parallel::DenseBesideRouted;
use crate::programs::decoder::builder::ParallelFfnStageNodes;
use magnitude_family_contracts::{RoutedFfn, Sublayer};

pub(super) fn scopes(block: usize) -> [WeightScope; 2] {
    DenseBesideRouted::scopes(SublayerIndex {
        block: block as u32,
        sublayer: 1,
    })
}

pub(super) struct Join<'a, T> {
    pub(super) base: &'a T,
    pub(super) output: &'a T,
    node: StepNodeId,
    args: TemplateArgBuilder,
}

impl<T> Join<'_, T> {
    pub(super) fn finish(self, nodes: &mut Vec<BoundNodeArgs>) {
        bind_node_args(nodes, self.node, self.args);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dense<'a, 'd, T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    stage: ParallelFfnStageNodes,
    binding: crate::ParallelBinding,
    ffn: &'d Sublayer,
    weights: &TargetWeights,
    scratch: &'a StepScratchBuffers<T, C>,
    block: usize,
    residual: &T,
    out: &T,
) -> Result<(&'d RoutedFfn, f32, Join<'a, T>), StepGraphError> {
    let mismatch = || {
        StepGraphError::DispatchFailed(format!("block {block} expected dense and routed branches"))
    };
    let Operator::Parallel(branches) = &ffn.op else {
        return Err(mismatch());
    };
    let [dense, routed] = branches.as_slice() else {
        return Err(mismatch());
    };
    let (Operator::DenseFfn(_), Operator::RoutedFfn(contract)) = (&dense.op, &routed.op) else {
        return Err(mismatch());
    };
    let [dense_scope, routed_scope] = scopes(block);
    let weight = |kind| {
        require_role(
            weights,
            WeightRole {
                scope: dense_scope,
                kind,
            },
        )
    };
    let norm = weight(WeightKind::InputNorm)?;
    let gate = weight(WeightKind::DenseGate)?;
    let up = weight(WeightKind::DenseUp)?;
    let down = weight(WeightKind::DenseDown)?;
    let missing =
        || StepGraphError::DispatchFailed(format!("block {block} missing parallel branch storage"));
    let inter = scratch
        .dense_inter
        .get(&binding.dense.features)
        .and_then(|d| d.inter_2d.as_ref())
        .ok_or_else(missing)?;
    let dense_out = scratch.parallel_dense_out.as_ref().ok_or_else(missing)?;
    let output = scratch.parallel_routed_out.as_ref().ok_or_else(missing)?;
    let base = scratch.zero_hidden.as_ref().ok_or_else(missing)?;

    let mut expand = TemplateArgBuilder::with_capacity(11);
    expand.push_view("residual", residual, false);
    expand.push_opt_tensor("norm", Some(norm.values.tensor()), false);
    expand.push_tensor("gate_weight", gate.values.tensor(), false);
    expand.push_tensor("up_weight", up.values.tensor(), false);
    expand.push_view("out_rows", &scratch.identity_rows, false);
    expand.push_expansion_companions(gate, up);
    expand.push_scalar_f32("eps", input_norm_eps(&dense.input));
    expand.push_view("out", inter, true);
    bind_node_args(nodes, stage.dense_expand, expand);
    bind_grouped_projection(nodes, stage.dense_down, inter, down, dense_out, 1)?;

    let dense_norm = weight(WeightKind::PostNorm)?;
    let routed_norm = require_role(
        weights,
        WeightRole {
            scope: routed_scope,
            kind: WeightKind::PostNorm,
        },
    )?;
    let tail_norm = require_weight(weights, block, 1, WeightKind::PostNorm)?;
    let mut args = TemplateArgBuilder::with_capacity(9);
    args.push_view("residual", residual, false);
    args.push_view("dense", dense_out, false);
    args.push_view("routed", output, false);
    args.push_tensor("dense_norm", dense_norm.values.tensor(), false);
    args.push_tensor("routed_norm", routed_norm.values.tensor(), false);
    args.push_tensor("norm", tail_norm.values.tensor(), false);
    args.push_scalar_f32("eps", output_norm_eps(&ffn.output));
    let scale = if binding.scaled {
        T::layer_scale(weights, block, 1)?
    } else {
        Some(1.0)
    };
    if let Some(scale) = scale {
        args.push_scalar_f32("scale", scale);
    }
    args.push_view("out", out, true);
    Ok((
        contract,
        input_norm_eps(&routed.input),
        Join {
            base,
            output,
            node: stage.moe_tail,
            args,
        },
    ))
}

pub(in crate::programs::decoder::bind) fn dense_specs(
    block: usize,
    binding: &crate::DenseBranchBinding,
    weight: impl Fn(WeightRole) -> Result<RegionWeight, StepGraphError>,
    precision: &PrecisionContract,
) -> Result<(entries::dense_expand::Spec, entries::project_rows::Spec), StepGraphError> {
    let [scope, _] = scopes(block);
    let dense_weight = |kind| weight(WeightRole { scope, kind });
    let gate = dense_weight(WeightKind::DenseGate)?;
    let up = dense_weight(WeightKind::DenseUp)?;
    let down = dense_weight(WeightKind::DenseDown)?;
    let dense = DenseBinding {
        features: binding.features,
        norm: binding.norm,
        gate: Some(gate.element),
        up: up.element,
        down: down.element,
        activation: binding.activation,
        function: binding.function,
        limit: binding.limit,
        tail: SublayerTail::Residual,
        scales: crate::DenseScales {
            gate: u64::from(gate.scaled),
            up: u64::from(up.scaled),
            down: u64::from(down.scaled),
        },
    };
    let expansion = gate.dense_expand(
        &up,
        compiled_ops::dense_expand_spec(&dense, true, precision.clone()),
    );
    let projection = down.project_rows(binding.activation, Element::f32(), precision.clone());
    Ok((expansion, projection))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_dense_specs_preserve_branch_companions() {
        let f16 = Element::f16();
        let binding = crate::DenseBranchBinding {
            features: 256,
            norm: f16,
            gate: f16,
            up: f16,
            down: f16,
            activation: f16,
            function: 0,
            limit: None,
        };
        let sublayer = SublayerIndex {
            block: 3,
            sublayer: 1,
        };
        assert_eq!(
            scopes(3)[1],
            WeightScope::TargetBranch {
                sublayer,
                branch: 1
            }
        );
        let (expand, down) = dense_specs(
            3,
            &binding,
            |role| {
                assert_eq!(
                    role.scope,
                    WeightScope::TargetBranch {
                        sublayer,
                        branch: 0
                    }
                );
                let (scaled, bounded) = match role.kind {
                    WeightKind::DenseGate => (true, false),
                    WeightKind::DenseUp => (false, true),
                    WeightKind::DenseDown => (true, true),
                    _ => panic!("unexpected dense role {role:?}"),
                };
                Ok(RegionWeight {
                    element: f16,
                    scaled,
                    bounded,
                })
            },
            &PrecisionContract::default(),
        )
        .unwrap();
        assert!(expand.has_gate_scale && !expand.has_gate_bound);
        assert!(!expand.has_up_scale && expand.has_up_bound);
        assert!(down.has_weight_scale && down.has_weight_bound);
    }
}
