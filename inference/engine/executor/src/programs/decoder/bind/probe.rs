//! Opt-in router replay. The selector publishes its own choices into per-layer
//! tensors. Consumers, including the file service, use the effective choices.

use super::super::builder::RouterProbeNodes;
use super::storage::BufferLayout;
use super::{
    BoundNodeArgs, Element, FeedForwardProgramSlot, RoutedScratch, StepGraphLayout,
    StepScratchBuffers, TargetProgramPlan, TemplateArgBuilder, Tensor, bind_node_args, f32_bytes,
    i32_bytes,
};
use crate::mesh::{RankRouterCapture, RouterProbeConfig};

#[derive(Clone)]
pub(in crate::programs::decoder) struct RouterCapture<T = Tensor> {
    layer: usize,
    residual: T,
    pub(super) routes: T,
    pub(super) scores: T,
}

impl RouterCapture {
    pub(in crate::programs::decoder) fn read(
        &self,
        rank: usize,
    ) -> Result<(usize, RankRouterCapture), String> {
        fn read<T>(tensor: &Tensor, decode: fn([u8; 4]) -> T) -> Result<Vec<T>, String> {
            let bytes = tensor.read_to_host().map_err(|e| e.to_string())?;
            Ok(bytes
                .chunks_exact(4)
                .map(|b| decode(b.try_into().unwrap()))
                .collect())
        }

        Ok((
            self.layer,
            RankRouterCapture {
                rank,
                pre_ffn_residual: read(&self.residual, f32::from_le_bytes)?,
                routes: read(&self.routes, i32::from_le_bytes)?,
                weights: read(&self.scores, f32::from_le_bytes)?,
            },
        ))
    }
}

pub(super) struct RouterProbeBuffers<T = Tensor> {
    pub(super) capture: Option<RouterCapture<T>>,
    input: Option<T>,
    pub(super) forced_routes: Option<T>,
    forced_scores: Option<T>,
}

impl RouterProbeBuffers {
    pub(super) fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        let inputs = [
            self.input.as_ref(),
            self.forced_routes.as_ref(),
            self.forced_scores.as_ref(),
        ];
        inputs.into_iter().flatten().chain(
            self.capture
                .iter()
                .flat_map(|c| [&c.residual, &c.routes, &c.scores]),
        )
    }

    pub(super) fn bind_input(
        &self,
        nodes: &mut Vec<BoundNodeArgs>,
        probe: RouterProbeNodes,
        hidden: &Tensor,
    ) {
        let mut copy = |node, src: &Tensor, dst: &Tensor| {
            let mut enc = TemplateArgBuilder::with_capacity(2);
            enc.push_tensor("input", src, false);
            enc.push_tensor("out", dst, true);
            bind_node_args(nodes, node, enc);
        };
        if let Some(node) = probe.replace_input {
            copy(node, self.input.as_ref().expect("override input"), hidden);
        }
        if let Some(node) = probe.capture {
            copy(
                node,
                hidden,
                &self.capture.as_ref().expect("probe capture").residual,
            );
        }
    }

    pub(super) fn choices(&self, scratch: &RoutedScratch) -> RoutedScratch {
        let mut active = scratch.clone();
        if let Some(capture) = &self.capture {
            active.routes = capture.routes.clone();
            active.scores = capture.scores.clone();
        }
        if let Some(routes) = &self.forced_routes {
            active.routes = routes.clone();
        }
        if let Some(scores) = &self.forced_scores {
            active.scores = scores.clone();
        }
        active
    }
}

impl StepScratchBuffers {
    pub(in crate::programs::decoder) fn bind_router_probes(
        &mut self,
        plan: &TargetProgramPlan,
        layout: &StepGraphLayout,
        config: &RouterProbeConfig,
    ) -> Result<(), super::StorageFailure> {
        // Each slot owns stable bindings for one plan and active row count.
        // Only the host-supplied inputs change between replays.
        let rows = self.rows as u64;
        let hidden = self.hidden_a.extents();
        if self.router_probes.is_empty() {
            let mut probes = Vec::with_capacity(layout.blocks.len());
            for (layer, block) in layout.blocks.iter().enumerate() {
                let probe = block.router_probe;
                let choices = || {
                    let selected = super::RoutedScratchShape::for_block(&plan.blocks()[layer])
                        .expect("routed layer")
                        .selected;
                    [rows, selected]
                };
                let capture = if probe.capture.is_some() {
                    Some(RouterCapture {
                        layer,
                        residual: self.charges.zeros(Element::f32(), hidden)?,
                        routes: self.charges.shared_zero(Element::u32(), &choices())?,
                        scores: self.charges.shared_zero(Element::f32(), &choices())?,
                    })
                } else {
                    None
                };
                probes.push(RouterProbeBuffers {
                    capture,
                    input: probe
                        .replace_input
                        .map(|_| self.charges.upload(Element::f32(), hidden))
                        .transpose()?,
                    forced_routes: probe
                        .force_routes
                        .then(|| self.charges.shared_zero(Element::u32(), &choices()))
                        .transpose()?,
                    forced_scores: probe
                        .force_scores
                        .then(|| self.charges.shared_zero(Element::f32(), &choices()))
                        .transpose()?,
                });
            }
            self.router_probes = probes;
        }
        for (layer, probe) in self.router_probes.iter_mut().enumerate() {
            let upload = |field: &str, dst: &mut Tensor, bytes: Vec<u8>| -> Result<(), super::StorageFailure> {
                if bytes.len() as u64 != dst.byte_len() {
                    return Err(format!(
                        "router probe {field} layer {layer}: expected {} elements, got {}",
                        dst.byte_len() / 4,
                        bytes.len() / 4
                    ).into());
                }
                dst.write_from_host(&bytes)
                    .map_err(|e| super::StorageFailure::from(e).context(&format!("router probe {field} layer {layer}")))?;
                seismic::kernel::record_host_tensor_shadow(dst, &bytes);
                Ok(())
            };
            if let Some(dst) = &mut probe.input {
                let (_, values) = config.override_ffn_input.as_ref().expect("input override");
                upload("override_ffn_input", dst, f32_bytes(values))?;
            }
            if let Some(dst) = &mut probe.forced_routes {
                let values = config.forced_routes.get(&layer).ok_or_else(|| {
                    format!("router probe missing forced_routes for layer {layer}")
                })?;
                let experts = match plan.blocks()[layer].feed_forward().expect("routed layer") {
                    FeedForwardProgramSlot::Routed(b) => b.experts,
                    FeedForwardProgramSlot::GeneralRouted(b) => b.shape.experts,
                    FeedForwardProgramSlot::Parallel(b) => b.routed.shape.experts,
                    FeedForwardProgramSlot::Dense(_) => unreachable!("dense router probe"),
                };
                if let Some(id) = values.iter().find(|&&id| id < 0 || id as u64 >= experts) {
                    return Err(format!(
                        "router probe layer {layer} expert {id} outside 0..{experts}"
                    ).into());
                }
                upload("forced_routes", dst, i32_bytes(values))?;
            }
            if let Some(dst) = &mut probe.forced_scores {
                let values = config.forced_scores.get(&layer).ok_or_else(|| {
                    format!("router probe missing forced_scores for layer {layer}")
                })?;
                upload("forced_scores", dst, f32_bytes(values))?;
            }
        }
        Ok(())
    }

    pub(in crate::programs::decoder) fn router_captures(&self) -> Vec<RouterCapture> {
        self.router_probes
            .iter()
            .filter_map(|probe| probe.capture.clone())
            .collect()
    }
}
