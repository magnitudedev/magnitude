//! Routed workload projection and live routed execution encode the same
//! arguments. Only live submission can reserve bank records or ring leases.
use super::*;
use compiled_ops::RouteDispatch;

pub(in crate::programs::decoder::bind) fn bind_owned<T: TemplateView>(
    pending: &mut Vec<BoundNodeArgs>,
    node: StepNodeId,
    experts: u64,
    key: RoutedScratchShape,
    r: &RoutedScratch<T>,
    start: u64,
    end: u64,
) {
    let sources = r.sources.as_ref();

    let mut own = TemplateArgBuilder::with_capacity(6);
    own.push_dim("E", experts);
    own.push_dim("R", key.experts);
    own.push_view("routes", &r.routes, false);
    own.push_scalar_u32("e_start", start as u32);
    if r.prefill.is_some() {
        own.push_scalar_u32("e_end", end as u32);
        own.push_view("owned", r.expert_routes(), true);
    } else {
        own.push_view("local", r.expert_routes(), true);
        own.push_view("sources", sources.expect("owned decode sources"), true);
    }
    bind_node_args(pending, node, own);
}

pub(in crate::programs::decoder::bind) fn publish<T: TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    route: StepNodeId,
    dispatch: RouteDispatch,
    key: RoutedScratchShape,
    r: &RoutedScratch<T>,
    mut enc: TemplateArgBuilder,
    eps: f32,
    general: Option<(f32, f32)>,
    routes: &T,
    scores: &T,
) {
    let sources = r.sources.as_ref();
    enc.push_scalar_f32("eps", eps);
    if let Some((norm_eps, scale)) = general {
        enc.push_scalar_f32("norm_eps", norm_eps);
        enc.push_scalar_f32("scale", scale);
    }
    enc.push_view("normalized", &r.normalized, true);
    enc.push_view("routes", routes, true);
    if general.is_some() {
        enc.push_view("weights", scores, true);
    } else {
        enc.push_view("scores", scores, true);
        enc.push_view("coefficient", &r.coefficient, true);
        if matches!(dispatch, RouteDispatch::Owned(_)) && r.prefill.is_none() {
            enc.push_view(
                "shared_product",
                r.shared_product.as_ref().expect("shared decode"),
                true,
            );
        }
    }
    if key.streamed {
        enc.push_view("sources", sources.expect("streamed choices"), true);
    }
    bind_node_args(nodes, route, enc);
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
struct StackShapes {
    gate: Option<Shape>,
    up: Shape,
    down: Shape,
    gate_scale: Option<Shape>,
    up_scale: Option<Shape>,
    down_scale: Option<Shape>,
    tier_gate: Option<Shape>,
    tier_up: Option<Shape>,
    tier_down: Option<Shape>,
    site: Option<(u32, Shape)>,
    flight: u32,
}

/// Observation owns only extents. The live caller still reserves placement,
/// register slots, leases and completion epochs from the active bank.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct ExpertShapes {
    digest: [u8; 32],
    layers: Vec<Option<StackShapes>>,
}

// Step lookup hashes the same immutable observation repeatedly. Full view
// equality still resolves collisions, including different tier extents.
impl std::hash::Hash for ExpertShapes {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write(&self.digest);
    }
}
impl ExpertShapes {
    pub(in crate::programs::decoder) fn observe(
        bank: &Arc<crate::experts::ExpertBank>,
        plan: &TargetProgramPlan,
    ) -> Result<Self, String> {
        use crate::experts::stream_ring::RingKind;
        let shape = |t: &Tensor| Shape(t.extents().to_vec());
        let mut layers = Vec::with_capacity(plan.blocks().len());
        for (idx, slot) in plan.blocks().iter().enumerate() {
            let Some((_, b)) = slot.bank().filter(|(_, b)| !b.resident) else {
                layers.push(None);
                continue;
            };
            let (w, down_scale) =
                stack(idx, slot, None, Some(bank)).map_err(|e| format!("{e:?}"))?;
            let site = if b.cpu_site {
                Some((
                    bank.stream_rings().ring(RingKind::CpuSite).record_count(),
                    shape(bank.site_policy(scope(idx, slot))?),
                ))
            } else {
                None
            };
            layers.push(Some(StackShapes {
                gate: w.gate.map(shape),
                up: shape(w.up),
                down: shape(w.down),
                gate_scale: w.gate_scale.map(shape),
                up_scale: w.up_scale.map(shape),
                down_scale: down_scale.map(shape),
                tier_gate: w.tier_gate.map(shape),
                tier_up: w.tier_up.map(shape),
                tier_down: w.tier_down.map(shape),
                site,
                flight: bank
                    .stream_rings()
                    .ring(RingKind::FileLanding)
                    .record_count(),
            }));
        }
        Ok(Self::new(layers))
    }
    pub(in crate::programs::decoder) fn digest(&self) -> [u8; 32] {
        self.digest
    }

    fn new(layers: Vec<Option<StackShapes>>) -> Self {
        use sha2::{Digest, Sha256};
        let mut digest = Sha256::new();
        digest.update(b"routed-views-v1");
        for layer in &layers {
            digest.update([u8::from(layer.is_some())]);
            let Some(w) = layer else {
                continue;
            };
            digest.update(w.flight.to_le_bytes());
            digest.update(w.site.as_ref().map_or(0, |s| s.0).to_le_bytes());
            for view in [
                w.gate.as_ref(),
                Some(&w.up),
                Some(&w.down),
                w.gate_scale.as_ref(),
                w.up_scale.as_ref(),
                w.down_scale.as_ref(),
                w.tier_gate.as_ref(),
                w.tier_up.as_ref(),
                w.tier_down.as_ref(),
                w.site.as_ref().map(|s| &s.1),
            ] {
                digest.update([u8::from(view.is_some())]);
                if let Some(Shape(dims)) = view {
                    digest.update((dims.len() as u64).to_le_bytes());
                    for dim in dims {
                        digest.update(dim.to_le_bytes());
                    }
                }
            }
        }
        Self {
            digest: digest.finalize().into(),
            layers,
        }
    }
}

fn scope(block: usize, slot: &crate::TargetBlockProgramSlot) -> WeightScope {
    if matches!(
        slot.feed_forward(),
        Some(FeedForwardProgramSlot::Parallel(_))
    ) {
        parallel::scopes(block)[1]
    } else {
        WeightScope::TargetSublayer(SublayerIndex {
            block: block as u32,
            sublayer: 1,
        })
    }
}

pub(in crate::programs::decoder::bind) fn capacity(
    rows: usize,
    selected: u64,
    start: u64,
    end: u64,
) -> u64 {
    (rows as u64 * selected).min(end - start).max(1)
}
fn tier_rows<T: TemplateView, W: TemplateView>(
    r: &RoutedScratch<T>,
    weights: &ExpertInputs<'_, W>,
) -> u64 {
    let slots = weights.up.extents()[0];
    let tier = weights.tier_down.map(|t| t.extents()[0]);
    // Grouped operators always have a primary stack. Without
    // a tier they bind the bank there as a read-only alias.
    // Carry its extent through every source certificate.
    tier.unwrap_or(if r.prefill.is_some() { slots } else { 0 })
}
pub(in crate::programs::decoder::bind) fn landing<T: TemplateView, W: TemplateView>(
    enc: &mut TemplateArgBuilder,
    r: &RoutedScratch<T>,
    weights: &ExpertInputs<'_, W>,
    key: RoutedScratchShape,
    start: u64,
    end: u64,
    capacity: u64,
    flight: u32,
    general: bool,
    forced: Option<&T>,
    placement: &T,
    signal: Option<usize>,
) -> TemplateArgBuilder {
    let slots = weights.up.extents()[0];
    let tier_rows = tier_rows(r, weights);
    let sources = r.sources.as_ref().expect("streamed choices");
    enc.push_dim("S", slots);
    enc.push_dim("TR", tier_rows);
    enc.push_dim("FLIGHT", u64::from(flight).max(1));
    enc.push_dim("LANES", 1);
    enc.push_dim("L", capacity);
    enc.push_dim("V", capacity);
    enc.push_dim("F", key.features);
    if general {
        enc.push_dim("EH", weights.up.extents()[2]);
    }
    enc.push_scalar_u32("e_start", start as u32);
    enc.push_scalar_u32("e_end", end as u32);
    enc.push_opt_view("forced_routes", forced, false);
    enc.push_view("placement", placement, false);
    let mut copy = TemplateArgBuilder::with_capacity(8);
    copy.push_dim("L", capacity);
    copy.push_dim("V", capacity);
    copy.push_dim("TR", tier_rows);
    if let Some(signal) = signal {
        copy.push_dynamic_ring_lease("file_ticket", signal);
    }
    copy.push_opt_view("gate_dst", weights.gate, true);
    copy.push_view("up_dst", weights.up, true);
    copy.push_view("down_dst", weights.down, true);
    copy.push_view("sources", sources, true);

    copy
}
pub(in crate::programs::decoder::bind) fn site<T: TemplateView, W: TemplateView>(
    r: &RoutedScratch<T>,
    weights: &ExpertInputs<'_, W>,
    experts: u64,
    flight: u32,
    policy: &impl TemplateView,
) -> TemplateArgBuilder {
    let slots = weights.up.extents()[0];
    let tier = weights.tier_down.map(|t| t.extents()[0]);
    let host = r.site.as_ref().expect("admitted site planes");
    let sources = r.sources.as_ref().expect("streamed choices");
    let mut site_args = TemplateArgBuilder::with_capacity(18);
    site_args.push_dim("E", experts);
    site_args.push_dim("S", slots);
    site_args.push_dim("TR", tier.expect("CPU site requires a host tier"));
    site_args.push_dim("FLIGHT", u64::from(flight).max(1));
    site_args.push_dim("LANES", 1);
    site_args.push_view("normalized", &r.normalized, false);
    site_args.push_view("routes", &r.routes, false);
    site_args.push_view("scores", &r.scores, false);
    site_args.push_view("sources", sources, true);
    site_args.push_view("policy", policy, false);
    site_args.push_view("site_rows", &host.rows, true);
    site_args.push_view("site_assignments", &host.assignments, true);
    site_args.push_view("site_routes", &host.routes, true);
    site_args.push_view("site_scores", &host.scores, true);

    site_args
}
pub(in crate::programs::decoder::bind) fn group<T: TemplateView, W: TemplateView>(
    r: &RoutedScratch<T>,
    weights: &ExpertInputs<'_, W>,
) -> TemplateArgBuilder {
    let slots = weights.up.extents()[0];
    let tier_rows = tier_rows(r, weights);
    let sources = r.sources.as_ref().expect("streamed choices");
    let pre = r.prefill.as_ref().expect("grouped expert scratch");
    let mut group = TemplateArgBuilder::with_capacity(6);
    group.push_dim("R", slots);
    group.push_dim("TR", tier_rows);
    group.push_view("routes", &r.routes, false);
    group.push_view("sources", sources, false);
    group.push_view("owned", r.expert_routes(), true);
    group.push_view("placement", &pre.placement, true);

    group
}

pub(in crate::programs::decoder::bind) fn stack<'a>(
    block_idx: usize,
    block_slot: &crate::TargetBlockProgramSlot,
    resident: Option<&'a TargetWeights>,
    expert_bank: Option<&'a Arc<crate::experts::ExpertBank>>,
) -> Result<(ExpertInputs<'a>, Option<&'a Tensor>), StepGraphError> {
    let gated = match block_slot.feed_forward() {
        Some(FeedForwardProgramSlot::Routed(_)) => true,
        Some(FeedForwardProgramSlot::GeneralRouted(b))
        | Some(FeedForwardProgramSlot::Parallel(crate::ParallelBinding { routed: b, .. })) => {
            b.shape.experts_expansion.gated
        }
        _ => unreachable!("routed block"),
    };
    let banked = block_slot.bank().is_some_and(|(_, b)| !b.resident);
    let has_tier = block_slot
        .bank()
        .is_some_and(|(_, b)| !b.resident && b.tier > 0);
    let ffn_scope = scope(block_idx, block_slot);
    let role = |kind| WeightRole {
        scope: ffn_scope,
        kind,
    };

    let (eg_t_opt, eu_t, ed_t, eg_scale, eu_scale, ed_scale) = if banked {
        let bank = expert_bank.ok_or_else(|| {
            StepGraphError::DispatchFailed(format!(
                "block {block_idx} requires live ExpertBank for streamed FFN"
            ))
        })?;
        let eg = if gated {
            Some(bank.records(role(WeightKind::ExpertGate)).map_err(|e| {
                StepGraphError::DispatchFailed(format!(
                    "block {block_idx} bank ExpertGate records: {e}"
                ))
            })?)
        } else {
            None
        };
        let eu = bank.records(role(WeightKind::ExpertUp)).map_err(|e| {
            StepGraphError::DispatchFailed(format!("block {block_idx} bank ExpertUp records: {e}"))
        })?;
        let ed = bank.records(role(WeightKind::ExpertDown)).map_err(|e| {
            StepGraphError::DispatchFailed(format!(
                "block {block_idx} bank ExpertDown records: {e}"
            ))
        })?;
        (
            eg,
            eu,
            ed,
            bank.expert_scale(role(WeightKind::ExpertGate)).ok(),
            bank.expert_scale(role(WeightKind::ExpertUp)).ok(),
            bank.expert_scale(role(WeightKind::ExpertDown)).ok(),
        )
    } else {
        let weights = resident.expect("resident stack");
        let eg_w = gated
            .then(|| require_role(weights, role(WeightKind::ExpertGate)))
            .transpose()?;
        let eu_w = require_role(weights, role(WeightKind::ExpertUp))?;
        let ed_w = require_role(weights, role(WeightKind::ExpertDown))?;
        (
            eg_w.map(|w| w.values.tensor()),
            eu_w.values.tensor(),
            ed_w.values.tensor(),
            eg_w.and_then(|w| w.scale.as_ref().map(|s| s.tensor())),
            eu_w.scale.as_ref().map(|s| s.tensor()),
            ed_w.scale.as_ref().map(|s| s.tensor()),
        )
    };
    let inputs = ExpertInputs::new(
        block_idx,
        ffn_scope,
        expert_bank.filter(|_| has_tier).map(Arc::as_ref),
        eg_t_opt,
        eu_t,
        ed_t,
        eg_scale,
        eu_scale,
    )?;

    Ok((inputs, ed_scale))
}
pub(in crate::programs::decoder::bind) fn project<C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<Shape, C>,
    block_idx: usize,
    experts: Option<&ExpertShapes>,
) -> Result<(), StepGraphError> {
    let block = &plan.blocks()[block_idx];
    if block
        .feed_forward()
        .and_then(FeedForwardProgramSlot::banked)
        .is_none()
    {
        return Ok(());
    }
    if block.bank().is_some_and(|(_, bank)| !bank.resident) {
        let Some(w) = experts
            .and_then(|x| x.layers.get(block_idx))
            .and_then(Option::as_ref)
        else {
            return Err(StepGraphError::DispatchFailed(format!(
                "unobserved streamed expert stack at block {block_idx}"
            )));
        };
        let inputs = ExpertInputs {
            gate: w.gate.as_ref(),
            up: &w.up,
            down: &w.down,
            gate_scale: w.gate_scale.as_ref(),
            up_scale: w.up_scale.as_ref(),
            tier_gate: w.tier_gate.as_ref(),
            tier_up: w.tier_up.as_ref(),
            tier_down: w.tier_down.as_ref(),
        };
        project_stack(
            nodes,
            layout,
            decoder,
            plan,
            weights,
            scratch,
            block_idx,
            (inputs, w.down_scale.as_ref()),
            Some(w),
        )
    } else {
        project_stack(
            nodes,
            layout,
            decoder,
            plan,
            weights,
            scratch,
            block_idx,
            stack(block_idx, block, Some(weights), None)?,
            None,
        )
    }
}

fn project_stack<C, W: TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<Shape, C>,
    block_idx: usize,
    inputs: (ExpertInputs<'_, W>, Option<&W>),
    stream: Option<&StackShapes>,
) -> Result<(), StepGraphError> {
    bind(
        nodes,
        layout,
        decoder,
        plan,
        weights,
        scratch,
        block_idx,
        true,
        true,
        inputs,
        None,
        |nodes, _, _, route, dispatch, experts, key, r, w, mut enc, eps, general| {
            let mut pending = Vec::new();
            let mut request = None;
            if let RouteDispatch::Streamed { land, after } = dispatch {
                let layer = stream.expect("streamed observation");
                let (start, end) = layout.owned_experts.unwrap_or((0, experts));
                let forced = layout.blocks[block_idx]
                    .router_probe
                    .force_routes
                    .then_some(&r.routes);
                let copy = landing(
                    &mut enc,
                    r,
                    w,
                    key,
                    start,
                    end,
                    capacity(scratch.rows, key.selected, start, end),
                    layer.flight,
                    general.is_some(),
                    forced,
                    &Shape(vec![experts]),
                    None,
                );
                bind_node_args(&mut pending, land, copy);
                match after {
                    compiled_ops::AfterLanding::Site(node) => {
                        let (flight, policy) = layer.site.as_ref().expect("admitted site policy");
                        bind_node_args(&mut pending, node, site(r, w, experts, *flight, policy));
                        request = Some(SiteSignal::Projected);
                    }
                    compiled_ops::AfterLanding::Group(node) => {
                        bind_node_args(&mut pending, node, group(r, w))
                    }
                    compiled_ops::AfterLanding::Expand => {}
                }
            }

            publish(
                nodes, route, dispatch, key, r, enc, eps, general, &r.routes, &r.scores,
            );
            match dispatch {
                RouteDispatch::Direct => {}
                RouteDispatch::Owned(node) => {
                    let (start, end) = layout.owned_experts.expect("owned expert range");
                    bind_owned(nodes, node, experts, key, r, start, end);
                }
                RouteDispatch::Streamed { .. } => nodes.extend(pending),
            }
            Ok(request)
        },
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::programs::decoder::bind) fn bind<T: TemplateView, C, W: TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    block_idx: usize,
    mut hidden_is_a: bool,
    mut streams_is_a: bool,
    (inputs, ed_scale): (ExpertInputs<'_, W>, Option<&W>),
    replay: Option<&RoutedScratch<T>>,
    mut bind_router: impl FnMut(
        &mut Vec<BoundNodeArgs>,
        usize,
        WeightScope,
        StepNodeId,
        RouteDispatch,
        u64,
        RoutedScratchShape,
        &RoutedScratch<T>,
        &ExpertInputs<'_, W>,
        TemplateArgBuilder,
        f32,
        Option<(f32, f32)>,
    ) -> Result<Option<SiteSignal>, StepGraphError>,
) -> Result<(bool, bool), StepGraphError> {
    let block_nodes = &layout.blocks[block_idx];
    let block_slot = &plan.blocks()[block_idx];
    let decoder_block = &decoder.blocks[block_idx];
    let has_streams = block_slot.block_streams().is_some();
    let active_hidden = |a| {
        if a {
            &scratch.hidden_a
        } else {
            &scratch.hidden_b
        }
    };
    let next_hidden = |a: bool| active_hidden(!a);
    let active_hidden_3d = |a| {
        if a {
            &scratch.hidden_a_3d
        } else {
            &scratch.hidden_b_3d
        }
    };
    let next_hidden_3d = |a: bool| active_hidden_3d(!a);
    let zero = (block_nodes.ffn_stream_join.is_some()
        || matches!(block_nodes.mixer, MixerStageNodes::BlockAttention(_)))
    .then(|| zero_base(scratch, decoder.hidden))
    .transpose()?;
    let stream_zero = zero.as_ref();
    match (block_nodes.ffn, block_slot.feed_forward()) {
        (Some(FfnStageNodes::Routed(r_nodes)), Some(FeedForwardProgramSlot::Routed(binding))) => {
            let ffn_sublayer = decoder_block.sublayers.get(1).ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "block {block_idx} missing Routed FFN sublayer 1"
                ))
            })?;
            let ffn_eps = input_norm_eps(&ffn_sublayer.input);
            let r_key = RoutedScratchShape::for_block(block_slot).expect("routed block");
            let r_scratch = scratch.routed.get(&r_key).ok_or_else(|| {
                StepGraphError::DispatchFailed(format!("missing Routed scratch for {r_key:?}"))
            })?;

            let r_scratch = replay.unwrap_or(r_scratch);

            let input_norm = has_sublayer_norm(&ffn_sublayer.input)
                .then(|| require_weight(weights, block_idx, 1, WeightKind::InputNorm))
                .transpose()?;
            let router_w = require_weight(weights, block_idx, 1, WeightKind::Router)?;
            let shared_router_w = require_weight(weights, block_idx, 1, WeightKind::SharedRouter)?;
            let sg_w = require_weight(weights, block_idx, 1, WeightKind::SharedGate)?;
            let su_w = require_weight(weights, block_idx, 1, WeightKind::SharedUp)?;
            let sd_w = require_weight(weights, block_idx, 1, WeightKind::SharedDown)?;

            let ffn_scope = scope(block_idx, block_slot);
            let mut enc = TemplateArgBuilder::with_capacity(26);
            enc.push_view("residual", active_hidden(hidden_is_a), false);
            enc.push_opt_tensor("norm", input_norm.map(|w| w.values.tensor()), false);
            enc.push_view("router", router_w.values.tensor(), false);
            enc.push_view("shared_router", shared_router_w.values.tensor(), false);
            if matches!(r_nodes.dispatch, compiled_ops::RouteDispatch::Owned(_))
                && r_nodes.group.is_none()
            {
                enc.push_view("shared_gate", sg_w.values.tensor(), false);
                enc.push_view("shared_up", su_w.values.tensor(), false);
            }
            enc.push_opt_view("expert_scale", ed_scale, false);
            let site_signal = bind_router(
                nodes,
                block_idx,
                ffn_scope,
                r_nodes.route,
                r_nodes.dispatch,
                binding.experts,
                r_key,
                r_scratch,
                &inputs,
                enc,
                ffn_eps,
                None,
            )?;

            let (res_in, inj_opt, res_out) = if let Some(zero) = stream_zero {
                (zero, None, next_hidden_3d(hidden_is_a))
            } else if has_streams {
                let st = scratch.streams.as_ref().ok_or_else(|| {
                    StepGraphError::DispatchFailed("missing streams scratch".into())
                })?;
                (
                    if streams_is_a {
                        &st.streams_a_3d
                    } else {
                        &st.streams_b_3d
                    },
                    Some(&st.inject),
                    if streams_is_a {
                        &st.streams_b_3d
                    } else {
                        &st.streams_a_3d
                    },
                )
            } else {
                (
                    active_hidden_3d(hidden_is_a),
                    None,
                    next_hidden_3d(hidden_is_a),
                )
            };

            if let Some(group_node) = r_nodes.group {
                // Prefill grouped path: `routed_group -> routed_experts -> routed_combine`
                let pre = r_scratch.prefill.as_ref().ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "block {block_idx} missing routed prefill scratch"
                    ))
                })?;
                inputs.bind_group(nodes, r_scratch, r_key, group_node, r_nodes.experts, None);

                let mut enc = TemplateArgBuilder::with_capacity(12);
                enc.push_view("residual", res_in, false);
                enc.push_opt_view("inject", inj_opt, false);
                enc.push_view("expert_output", &pre.expert_output, false);
                enc.push_view("inverse", &pre.inverse, false);
                enc.push_view("used", &pre.used, false);
                enc.push_view("scores", &r_scratch.scores, false);
                enc.push_view("normalized", &r_scratch.normalized, false);
                enc.push_view("coefficient", &r_scratch.coefficient, false);
                enc.push_view("shared_gate", sg_w.values.tensor(), false);
                enc.push_view("shared_up", su_w.values.tensor(), false);
                enc.push_view("shared_down", sd_w.values.tensor(), false);
                enc.push_view("out", res_out, true);
                bind_node_args(nodes, r_nodes.output, enc);
            } else {
                // Decode / Verify path:
                // - Resident: `routed_expand -> routed_output`
                // - Streamed: `routed_gate_up` + `dense_expand` (shared) -> `routed_output_streamed`
                let exp_prod = r_scratch.expert_product.as_ref().ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "block {block_idx} missing routed decode expert_product scratch"
                    ))
                })?;
                let sh_prod = r_scratch.shared_product.as_ref().ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "block {block_idx} missing routed shared_product scratch"
                    ))
                })?;

                if r_scratch.sources.is_some() {
                    if let Some(sh_exp_node) = r_nodes.shared_expand {
                        let mut enc = TemplateArgBuilder::with_capacity(11);
                        enc.push_view("residual", active_hidden(hidden_is_a), false);
                        enc.push_opt_tensor("norm", input_norm.map(|w| w.values.tensor()), false);
                        enc.push_view("gate_weight", sg_w.values.tensor(), false);
                        enc.push_view("up_weight", su_w.values.tensor(), false);
                        enc.push_view("out_rows", &scratch.identity_rows, false);
                        enc.push_expansion_companions(sg_w, su_w);
                        enc.push_scalar_f32("eps", ffn_eps);
                        enc.push_view("out", sh_prod, true);
                        bind_node_args(nodes, sh_exp_node, enc);
                    }

                    inputs.bind_expansion(nodes, r_scratch, r_key, r_nodes.experts);
                } else {
                    let mut enc = TemplateArgBuilder::with_capacity(10);
                    enc.push_view("normalized", &r_scratch.normalized, false);
                    enc.push_view("routes", &r_scratch.routes, false);
                    enc.push_view("expert_gate", inputs.gate.expect("gated experts"), false);
                    enc.push_view("expert_up", inputs.up, false);
                    enc.push_view("shared_gate", sg_w.values.tensor(), false);
                    enc.push_view("shared_up", su_w.values.tensor(), false);
                    enc.push_opt_view("gate_scale", inputs.gate_scale, false);
                    enc.push_opt_view("up_scale", inputs.up_scale, false);
                    enc.push_view("expert_product", exp_prod, true);
                    enc.push_view("shared_product", sh_prod, true);
                    bind_node_args(nodes, r_nodes.experts, enc);
                }
                let mut enc = TemplateArgBuilder::with_capacity(13);
                if inputs.tier_down.is_none() {
                    enc.push_dim("TR", 0);
                }
                enc.push_view("residual", res_in, false);
                enc.push_opt_view("inject", inj_opt, false);
                enc.push_view("expert_product", exp_prod, false);
                enc.push_view("shared_product", sh_prod, false);
                r_scratch.push_expert_sources(&mut enc, "sources");
                enc.push_view("scores", &r_scratch.scores, false);
                enc.push_view("coefficient", &r_scratch.coefficient, false);
                enc.push_view("expert_down", inputs.down, false);
                enc.push_opt_view("tier_down", inputs.tier_down, false);
                enc.push_view("shared_down", sd_w.values.tensor(), false);
                if let Some(request) = site_signal {
                    request.bind(&mut enc);
                } else if r_key.streamed {
                    enc.push_opt_tensor("site_ticket", None, false);
                }
                enc.push_view("out", res_out, true);
                bind_node_args(nodes, r_nodes.output, enc);
            }

            if inj_opt.is_some() {
                streams_is_a = !streams_is_a;
            } else if !layout.reduces_into_residual(r_nodes.output) {
                hidden_is_a = !hidden_is_a;
            }
        }
        (Some(stage), Some(slot)) => {
            let ffn_sublayer = decoder_block.sublayers.get(1).ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "block {block_idx} missing routed FFN sublayer 1"
                ))
            })?;
            let (g_nodes, binding, routed_contract, ffn_eps, join) =
                match (stage, slot, &ffn_sublayer.op) {
                    (
                        FfnStageNodes::GeneralRouted(g),
                        FeedForwardProgramSlot::GeneralRouted(b),
                        Operator::RoutedFfn(op),
                    ) => (g, b, op.as_ref(), input_norm_eps(&ffn_sublayer.input), None),
                    (FfnStageNodes::Parallel(p), FeedForwardProgramSlot::Parallel(b), _) => {
                        let (op, eps, join) = parallel::dense(
                            nodes,
                            p,
                            b,
                            ffn_sublayer,
                            weights,
                            scratch,
                            block_idx,
                            active_hidden(hidden_is_a),
                            next_hidden(hidden_is_a),
                        )?;
                        (p.routed, b.routed, op, eps, Some(join))
                    }
                    _ => {
                        return Err(StepGraphError::DispatchFailed(format!(
                            "block {block_idx} routed FFN contract mismatch"
                        )));
                    }
                };
            let ffn_scope = scope(block_idx, block_slot);
            let weight_at = |kind| {
                require_role(
                    weights,
                    WeightRole {
                        scope: ffn_scope,
                        kind,
                    },
                )
            };
            let r_key = RoutedScratchShape::for_block(block_slot).expect("routed block");
            let r_scratch = scratch.routed.get(&r_key).ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "missing GeneralRouted scratch for {r_key:?}"
                ))
            })?;

            let r_scratch = replay.unwrap_or(r_scratch);

            let norm = (!binding.plain_input)
                .then(|| weight_at(WeightKind::InputNorm))
                .transpose()?
                .map(|w| w.values.tensor());
            let router_norm = if binding.shape.router_norm {
                Some(weight_at(WeightKind::RouterInputNorm)?.values.tensor())
            } else {
                norm
            };
            let router_w = weight_at(WeightKind::Router)?;
            let bias_w = if binding.shape.bias {
                Some(weight_at(WeightKind::RouterSelectionBias)?)
            } else {
                None
            };
            let media_bias_w = if binding.shape.media_bias {
                Some(weight_at(WeightKind::RouterMediaSelectionBias)?)
            } else {
                None
            };
            // Compute the shared branch before the router while
            // keeping the original input live for both expansions.
            let has_shared = g_nodes.shared_expand.is_some() && g_nodes.shared_output.is_some();
            if let (Some(se_node), Some(so_node), Some((sg_el, _, _))) =
                (g_nodes.shared_expand, g_nodes.shared_output, binding.shared)
            {
                let sh_prod = r_scratch.shared_product.as_ref().ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "block {block_idx} missing GeneralRouted shared_product scratch"
                    ))
                })?;
                let su_w = weight_at(WeightKind::SharedUp)?;
                let sd_w = weight_at(WeightKind::SharedDown)?;
                if sg_el.is_some() {
                    let sg_w = weight_at(WeightKind::SharedGate)?;
                    let mut enc = TemplateArgBuilder::with_capacity(11);
                    enc.push_view("residual", active_hidden(hidden_is_a), false);
                    enc.push_opt_tensor("norm", norm, false);
                    enc.push_view("gate_weight", sg_w.values.tensor(), false);
                    enc.push_view("up_weight", su_w.values.tensor(), false);
                    enc.push_view("out_rows", &scratch.identity_rows, false);
                    enc.push_expansion_companions(sg_w, su_w);
                    enc.push_scalar_f32("eps", ffn_eps);
                    enc.push_view("out", sh_prod, true);
                    bind_node_args(nodes, se_node, enc);
                } else {
                    let mut enc = TemplateArgBuilder::with_capacity(7);
                    enc.push_view("residual", active_hidden(hidden_is_a), false);
                    enc.push_opt_tensor("norm", norm, false);
                    enc.push_view("up_weight", su_w.values.tensor(), false);
                    enc.push_view("out_rows", &scratch.identity_rows, false);
                    enc.push_opt_tensor("up_scale", su_w.scale.as_ref().map(|s| s.tensor()), false);
                    enc.push_scalar_f32("eps", ffn_eps);
                    enc.push_view("out", sh_prod, true);
                    bind_node_args(nodes, se_node, enc);
                }

                if let Some(shared_norm) = g_nodes.shared_norm {
                    bind_grouped_projection(
                        nodes,
                        so_node,
                        sh_prod,
                        sd_w,
                        &scratch.tail_proj_f32,
                        1,
                    )?;
                    let weight = weight_at(WeightKind::SharedOutputNorm)?;
                    let eps = f32::from_bits(
                        binding
                            .shape
                            .shared_output_norm_epsilon
                            .expect("shared RMS"),
                    );
                    let mut enc = TemplateArgBuilder::with_capacity(7);
                    enc.push_view(
                        "residual",
                        scratch.zero_hidden.as_ref().expect("shared RMS zero"),
                        false,
                    );
                    enc.push_view("projected", &scratch.tail_proj_f32, false);
                    enc.push_view("norm", weight.values.tensor(), false);
                    enc.push_view("out_rows", &scratch.identity_rows, false);
                    enc.push_scalar_f32("eps", eps);
                    enc.push_scalar_f32("scale", 1.);
                    enc.push_view("out", next_hidden(hidden_is_a), true);
                    bind_node_args(nodes, shared_norm, enc);
                } else {
                    let residual = if block_nodes.ffn_tail.is_some() {
                        scratch.zero_hidden_3d.as_ref().expect("gated shared zero")
                    } else {
                        stream_zero.unwrap_or(active_hidden_3d(hidden_is_a))
                    };
                    bind_routed_output(
                        nodes,
                        so_node,
                        residual,
                        sh_prod,
                        sd_w,
                        &scratch.identity_rows,
                        next_hidden_3d(hidden_is_a),
                    );
                }
            }

            // Node: `routed_select` or `routed_select_streamed`
            let norm_eps = match routed_contract.router.normalization {
                magnitude_family_contracts::RouteNormalization::SumPlusEpsilon(e)
                | magnitude_family_contracts::RouteNormalization::ClampedSum(e) => e as f32,
                magnitude_family_contracts::RouteNormalization::None
                | magnitude_family_contracts::RouteNormalization::Sum => 0.0f32,
            };
            let mut enc = TemplateArgBuilder::with_capacity(30);
            enc.push_view("residual", active_hidden(hidden_is_a), false);
            enc.push_opt_tensor("norm", norm, false);
            enc.push_opt_tensor("router_norm", router_norm, false);
            enc.push_view("router", router_w.values.tensor(), false);
            enc.push_opt_tensor("bias", bias_w.map(|w| w.values.tensor()), false);
            enc.push_opt_tensor("media_bias", media_bias_w.map(|w| w.values.tensor()), false);
            enc.push_opt_view(
                "media_mask",
                binding.shape.media_bias.then(|| {
                    scratch
                        .media_mask
                        .as_ref()
                        .expect("media_mask allocated when plan.has_media_mask()")
                }),
                false,
            );
            if binding.shape.expert_scale {
                enc.push_view(
                    "expert_scale",
                    weight_at(WeightKind::ExpertScale)?.values.tensor(),
                    false,
                );
            } else {
                enc.push_opt_view("expert_scale", ed_scale, false);
            }
            let site_signal = bind_router(
                nodes,
                block_idx,
                ffn_scope,
                g_nodes.select,
                g_nodes.dispatch,
                binding.shape.experts,
                r_key,
                r_scratch,
                &inputs,
                enc,
                ffn_eps,
                Some((norm_eps, routed_contract.router.scale as f32)),
            )?;

            if let Some(down) = g_nodes.latent_down {
                let weight = weight_at(WeightKind::LatentDown)?;
                bind_grouped_projection(
                    nodes,
                    down,
                    &r_scratch.normalized,
                    weight,
                    r_scratch.latent_input.as_ref().expect("latent input"),
                    1,
                )?;
            }
            bind_routed_rotations(nodes, &g_nodes, r_scratch, routed_contract.input_basis)?;
            let norm = if binding.expert_output_norm.is_some() {
                let weight = weight_at(WeightKind::ExpertOutputNorm)?;
                let eps = f32::from_bits(
                    binding
                        .shape
                        .expert_output_norm_epsilon
                        .expect("expert RMS"),
                );
                Some((weight.values.tensor(), eps))
            } else {
                None
            };
            // The residual stays live until the complete rank sum has been gated.
            let add_residual = layout.reduces_into_residual(g_nodes.tail());
            let base = if let Some(join) = &join {
                join.base
            } else if has_shared {
                next_hidden(hidden_is_a)
            } else if stream_zero.is_some() || block_nodes.ffn_tail.is_some() {
                scratch.zero_hidden.as_ref().expect("zero projection base")
            } else {
                active_hidden(hidden_is_a)
            };
            let out = if let Some(join) = &join {
                join.output
            } else if block_nodes.ffn_tail.is_some() || (has_shared && add_residual) {
                &scratch.tail_proj_f32
            } else if has_shared {
                active_hidden(hidden_is_a)
            } else {
                next_hidden(hidden_is_a)
            };
            let base_t = r_scratch.latent_zero.as_ref().unwrap_or(base);
            let out_t = r_scratch.latent_sum.as_ref().unwrap_or(out);

            if let Some(group_node) = g_nodes.group {
                // Prefill grouped path: `routed_group -> routed_experts[_up] -> routed_scatter`
                let pre = r_scratch.prefill.as_ref().ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "block {block_idx} missing GeneralRouted prefill scratch"
                    ))
                })?;
                inputs.bind_group(
                    nodes,
                    r_scratch,
                    r_key,
                    group_node,
                    g_nodes.experts,
                    routed_contract.input_basis,
                );

                let output = if let Some(node) = g_nodes.group_norm {
                    let (weight, eps) = norm.expect("grouped RMS");
                    let result = r_scratch
                        .normalized_output
                        .as_ref()
                        .expect("normalized groups");
                    let mut enc = TemplateArgBuilder::with_capacity(8);
                    enc.push_dim("M", r_scratch.routes.extents()[0]);
                    enc.push_view("rows", &pre.expert_output, false);
                    enc.push_view("experts", &pre.blocks, false);
                    enc.push_view("used", &pre.used, false);
                    enc.push_view("order", &pre.order, false);
                    enc.push_view("norm", weight, false);
                    enc.push_scalar_f32("eps", eps);
                    enc.push_view("result", result, true);
                    bind_node_args(nodes, node, enc);
                    result
                } else {
                    &pre.expert_output
                };
                let mut enc = TemplateArgBuilder::with_capacity(6);
                enc.push_view("base", base_t, false);
                enc.push_view("expert_output", output, false);
                enc.push_view("inverse", &pre.inverse, false);
                enc.push_view("used", &pre.used, false);
                enc.push_view("weights", &r_scratch.scores, false);
                enc.push_view("out", out_t, true);
                bind_node_args(nodes, g_nodes.combine, enc);
            } else {
                // Decode / Verify path: `routed_gate_up`/`routed_up` -> `routed_down`
                inputs.bind_expansion(nodes, r_scratch, r_key, g_nodes.experts);
                inputs.bind_down(nodes, r_scratch, &g_nodes, site_signal, norm, base_t, out_t);
            }

            if let Some(up) = g_nodes.latent_up {
                let weight = weight_at(WeightKind::LatentUp)?;
                let shape = [scratch.rows as u64, 1, decoder.hidden];
                let view = |t: &T| {
                    t.reshape(&shape).map_err(|e| {
                        StepGraphError::DispatchFailed(format!("latent residual view: {e}"))
                    })
                };
                bind_routed_output(
                    nodes,
                    up,
                    &view(base)?,
                    out_t,
                    weight,
                    &scratch.identity_rows,
                    &view(out)?,
                );
            }
            if let Some(join) = join {
                join.finish(nodes);
                hidden_is_a = !hidden_is_a;
            } else if let Some(tail) = block_nodes.ffn_tail {
                let post_norm = require_weight(weights, block_idx, 1, WeightKind::PostNorm)?;
                let gate = require_weight(weights, block_idx, 1, WeightKind::ResidualScale)?;
                let mut enc = TemplateArgBuilder::with_capacity(7);
                enc.push_view("residual", active_hidden(hidden_is_a), false);
                enc.push_view("projected", out, false);
                enc.push_view("norm", post_norm.values.tensor(), false);
                enc.push_view("gate", gate.values.tensor(), false);
                enc.push_view("out_rows", &scratch.identity_rows, false);
                enc.push_scalar_f32("eps", output_norm_eps(&ffn_sublayer.output));
                enc.push_view("out", next_hidden(hidden_is_a), true);
                bind_node_args(nodes, tail, enc);
                hidden_is_a = !hidden_is_a;
            } else if !has_shared && !add_residual {
                hidden_is_a = !hidden_is_a;
            }
        }
        _ => unreachable!("routed block stage mismatch"),
    }
    Ok((hidden_is_a, streams_is_a))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routed_observation_separates_bank_tier_and_transport_extents() {
        let shapes = |slots, tier, flight, policy| {
            ExpertShapes::new(vec![Some(StackShapes {
                gate: None,
                up: Shape(vec![slots, 128, 256]),
                down: Shape(vec![slots, 256, 128]),
                gate_scale: None,
                up_scale: None,
                down_scale: None,
                tier_gate: None,
                tier_up: Some(Shape(vec![tier, 128, 256])),
                tier_down: Some(Shape(vec![tier, 256, 128])),
                site: Some((2, Shape(vec![policy]))),
                flight,
            })])
        };
        let base = shapes(4, 6, 2, 9);
        assert_eq!(base, shapes(4, 6, 2, 9));
        for other in [
            shapes(5, 6, 2, 9),
            shapes(4, 7, 2, 9),
            shapes(4, 6, 3, 9),
            shapes(4, 6, 2, 10),
            ExpertShapes::new(vec![None]),
        ] {
            assert_ne!(base.digest(), other.digest());
        }
    }
}
