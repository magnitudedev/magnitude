//! Bind the row producer and the selected reads. A first-source indexer
//! returns logical unit ordinals for a bitmap. A second-source indexer
//! returns physical row indices, optionally through a candidate list.
use super::*;

pub(super) fn rounding(enc: &mut TemplateArgBuilder, r: crate::planning::RoundingArgs) {
    enc.push_scalar_i32("block", r.block);
    enc.push_scalar_i32("element", r.element);
    enc.push_scalar_i32("rounding_scale", r.scale);
    enc.push_scalar_f32("amax_floor", r.amax_floor());
}

pub(super) struct Window<'a, U> {
    pub domain: usize,
    pub rows: &'a U,
    pub coords: &'a U,
    pub slab: u32,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pool<T: TemplateView, U: TemplateView>(
    u: &T,
    g: Option<&T>,
    position: Option<&Tensor>,
    norm: &Tensor,
    bias: Option<&Tensor>,
    rotary: &RotaryBuffers<U>,
    coordinates: &T,
    window: Option<Window<'_, U>>,
    domain: usize,
    block_rows: &U,
    slab: u32,
    eps: f32,
    r: crate::planning::RoundingArgs,
    latent: &T,
    latent_rows: &T,
    latent_coordinates: &T,
) -> TemplateArgBuilder {
    let mut enc = TemplateArgBuilder::with_capacity(26);
    enc.push_view("u", u, false);
    if window.is_some() {
        enc.push_opt_view("g", g, false);
        enc.push_opt_tensor("position", position, false);
    }
    enc.push_view("norm", norm, false);
    enc.push_opt_tensor("bias", bias, false);
    push_rotary(&mut enc, rotary, coordinates);
    if let Some(w) = &window {
        enc.push_dynamic_tensor(
            "window_visible",
            DynamicTensorSlot::HistoryVisible(w.domain),
            false,
        );
        enc.push_dynamic_tensor(
            "window_destinations",
            DynamicTensorSlot::HistoryDestinations(w.domain),
            false,
        );
    }
    enc.push_dynamic_tensor(
        "block_destinations",
        DynamicTensorSlot::HistoryDestinations(domain),
        false,
    );
    if let Some(w) = &window {
        enc.push_view("window_rows", w.rows, true);
        enc.push_view("window_coordinates", w.coords, true);
    }
    enc.push_view("block_rows", block_rows, true);
    if let Some(w) = window {
        enc.push_scalar_u32("win_slab", w.slab);
    }
    enc.push_scalar_u32("blk_slab", slab);
    enc.push_scalar_f32("eps", eps);
    rounding(&mut enc, r);
    enc.push_view("latent", latent, true);
    enc.push_view("latent_rows", latent_rows, true);
    enc.push_view("latent_coordinates", latent_coordinates, true);
    enc
}
fn push_rotary<T: TemplateView, U: TemplateView>(
    enc: &mut TemplateArgBuilder,
    rot: &RotaryBuffers<U>,
    coord: &T,
) {
    enc.push_view("rotary_components", &rot.components, false);
    enc.push_view("rotary_frequencies", &rot.frequencies, false);
    enc.push_view("rotary_amplitudes", &rot.amplitudes, false);
    enc.push_view("coordinates", coord, false);
}

pub(super) enum Picks<'a, T> {
    Units,
    Physical { candidates: Option<&'a T> },
}

#[allow(clippy::too_many_arguments)]
pub(super) fn score<T: TemplateView, U: TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    score_node: StepNodeId,
    topk_node: StepNodeId,
    indexer: crate::planning::IndexerBinding,
    query: &T,
    norm: Option<&Tensor>,
    heads: Option<&T>,
    rot: &RotaryBuffers<U>,
    coordinates: &T,
    keys: &U,
    domain: usize,
    slab: u32,
    scale: f32,
    eps: f32,
    scores: &T,
    picks: &T,
    kind: Picks<'_, T>,
) {
    score_slice(
        nodes,
        score_node,
        topk_node,
        indexer,
        query,
        norm,
        heads,
        rot,
        coordinates,
        keys,
        domain,
        None,
        slab,
        scale,
        eps,
        scores,
        picks,
        kind,
    );
}

#[allow(clippy::too_many_arguments)]
fn score_slice<T: TemplateView, U: TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    score: StepNodeId,
    topk: StepNodeId,
    indexer: crate::planning::IndexerBinding,
    query: &T,
    norm: Option<&Tensor>,
    heads: Option<&T>,
    rot: &RotaryBuffers<U>,
    coordinates: &T,
    keys: &U,
    domain: usize,
    tile: Option<(u64, u64)>,
    slab: u32,
    scale: f32,
    eps: f32,
    scores: &T,
    picks: &T,
    kind: Picks<'_, T>,
) {
    let visible_slot = match tile {
        Some((start, len)) => DynamicTensorSlot::HistoryVisibleSlice { domain, start, len },
        None => DynamicTensorSlot::HistoryVisible(domain),
    };
    let complete_slot = match tile {
        Some((start, len)) => DynamicTensorSlot::HistoryCompleteSlice { domain, start, len },
        None => DynamicTensorSlot::HistoryComplete(domain),
    };
    let spans = |enc: &mut TemplateArgBuilder, logical| match &kind {
        Picks::Physical {
            candidates: Some(pool),
        } => enc.push_view("spans", *pool, false),
        Picks::Units if logical => {
            enc.push_dynamic_tensor("spans", DynamicTensorSlot::HistoryUnitRanges(domain), false)
        }
        _ => enc.push_dynamic_tensor("spans", visible_slot, false),
    };
    let mut enc = TemplateArgBuilder::with_capacity(18);
    enc.push_dim("S", indexer.width - 2 * rot.components.extents()[0]);
    enc.push_view("query", query, false);
    enc.push_opt_tensor("query_norm", norm, false);
    enc.push_opt_view("head_weights", heads, false);
    push_rotary(&mut enc, rot, coordinates);
    enc.push_view("keys", keys, false);
    spans(&mut enc, false);
    enc.push_scalar_f32("scale", scale);
    enc.push_scalar_f32("eps", eps);
    rounding(&mut enc, indexer.query_rounding);
    enc.push_scalar_u32("slab_rows", slab);
    enc.push_view("scores", scores, true);
    bind_node_args(nodes, score, enc);

    let mut enc = TemplateArgBuilder::with_capacity(5);
    enc.push_view("scores", scores, false);
    enc.push_dynamic_tensor("complete", complete_slot, false);
    spans(&mut enc, true);
    enc.push_view("selected", picks, true);
    // A token read also appends its incomplete tail unit. Physical
    // selected rows never synthesize a sentinel outside the slab.
    enc.push_dim(
        "TB",
        keys.extents()[0] + u64::from(matches!(kind, Picks::Units)),
    );
    bind_node_args(nodes, topk, enc);
}
#[allow(clippy::too_many_arguments)]
pub(super) fn bind<T: TemplateView, U: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    stage: compiled_ops::PickedStageNodes,
    planes: &PickedPlanes<U>,
    block: usize,
    scratch: &StepScratchBuffers<T, C>,
    binding: crate::AttentionBinding,
    attn: &magnitude_family_contracts::Attention,
    weights: &TargetWeights,
    hidden: &T,
    norm: Option<&WeightBinding>,
    eps: f32,
    rank: &T,
    rot: &RotaryBuffers<U>,
) -> Result<(), StepGraphError> {
    use crate::operators::attention::{
        PickedSource, admitted_pooled_norm, low_rank_query, picked_source,
    };
    use mixer::projection;
    let weight = |kind| require_weight(weights, block, 0, kind);
    let buf = &scratch.picked[&block];
    let src = picked_source(attn)
        .expect("admitted history")
        .expect("picked source");
    let indexer = match src {
        PickedSource::Own { indexer, .. } | PickedSource::Reindex { indexer, .. } => indexer,
        PickedSource::Reused { .. } => unreachable!("reused picks have no producer"),
    };
    let idx = binding.picked.and_then(|p| p.indexer()).expect("indexer");
    let rank_eps = low_rank_query(attn).expect("ranked indexer").1 as f32;
    let q = projection(
        rank,
        Some(weight(WeightKind::QueryDownNorm)?),
        rank_eps,
        [
            Some((weight(WeightKind::IndexerQuery)?, &buf.query_2d)),
            None,
            None,
            None,
            None,
            None,
        ],
    );
    bind_node_args(nodes, stage.query, q);
    if let Some(heads) = stage.heads {
        let out = buf.head_weights.as_ref().expect("projected head weights");
        bind_node_args(
            nodes,
            heads,
            projection(
                hidden,
                norm,
                eps,
                [
                    Some((weight(WeightKind::IndexerHeadWeights)?, out)),
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
            ),
        );
    }
    if let Some(owner) = stage.own {
        let prod = buf.producer.as_ref().expect("pooled views");
        let PickedSource::Own { rows, .. } = src else {
            unreachable!("producer owns pooled rows")
        };
        let crate::PickedBinding::Own(cfg) = binding.picked.unwrap() else {
            unreachable!("pooled binding")
        };
        let gate = prod
            .g
            .as_ref()
            .map(|dst| weight(WeightKind::PooledGate).map(|w| (w, dst)))
            .transpose()?;
        bind_node_args(
            nodes,
            owner.project,
            projection(
                hidden,
                norm,
                eps,
                [
                    gate,
                    Some((weight(WeightKind::PooledProjection)?, &prod.u)),
                    None,
                    None,
                    None,
                    None,
                ],
            ),
        );
        let window = planes.window.as_ref().map(|win| Window {
            domain: win.domain,
            slab: win.slab_rows,
            rows: &win.projections,
            coords: &win.coords,
        });
        assert_eq!(window.is_some(), cfg.rate > 1);
        let enc = pool(
            &prod.u,
            prod.g.as_ref(),
            None,
            weight(WeightKind::PooledNorm)?.values.tensor(),
            None,
            rot,
            &scratch.coordinates,
            window,
            planes.block_domain,
            &planes.block_rows,
            planes.block_slab_rows,
            admitted_pooled_norm(rows).epsilon as f32,
            cfg.rounding,
            &prod.latent,
            &prod.latent_rows,
            &prod.latent_coordinates,
        );
        bind_node_args(nodes, owner.pool, enc);
        bind_node_args(
            nodes,
            owner.key_project,
            projection(
                &prod.latent,
                None,
                eps,
                [
                    Some((weight(WeightKind::IndexerKey)?, &prod.key)),
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
            ),
        );
        let IndexerKeys::Latent { norm, .. } = &indexer.keys else {
            unreachable!("own indexer projects latent keys")
        };
        let mut enc = TemplateArgBuilder::with_capacity(15);
        enc.push_dim("S", idx.width - 2 * binding.shape.widths.rotary_pairs);
        enc.push_view("key", &prod.key, false);
        enc.push_view(
            "key_norm",
            weight(WeightKind::IndexerKeyNorm)?.values.tensor(),
            false,
        );
        enc.push_view("latent_rows", &prod.latent_rows, false);
        push_rotary(&mut enc, rot, &prod.latent_coordinates);
        enc.push_view("keys", &planes.keys, true);
        enc.push_scalar_f32("eps", norm.epsilon as f32);
        enc.push_scalar_i32("block", idx.key_rounding.block);
        enc.push_scalar_i32("element", idx.key_rounding.element);
        enc.push_scalar_i32("scale", idx.key_rounding.scale);
        enc.push_scalar_f32("amax_floor", idx.key_rounding.amax_floor());
        enc.push_scalar_u32("slab_rows", planes.block_slab_rows);
        bind_node_args(nodes, owner.keys, enc);
    }
    let query_norm = (idx.query_norm > 0)
        .then(|| weight(WeightKind::IndexerQueryNorm))
        .transpose()?;
    let query_eps = match &indexer.query.norm {
        HeadNorm::None => eps,
        HeadNorm::Rms(n) => n.epsilon as f32,
        _ => unreachable!("validated pooled query norm"),
    };
    let candidates = planes.candidate_producer.map(|source| {
        &scratch.picked[&(source as usize)]
            .candidates
            .as_ref()
            .expect("candidate producer")
            .pool
    });
    let chunks = buf.chunks();
    if chunks == 1 {
        score(
            nodes,
            stage.score,
            stage.topk,
            idx,
            &buf.query_3d,
            query_norm.map(|w| w.values.tensor()),
            buf.head_weights.as_ref(),
            rot,
            &scratch.coordinates,
            &planes.keys,
            planes.block_domain,
            planes.block_slab_rows,
            indexer.scale as f32,
            query_eps,
            &buf.scores,
            &buf.picks,
            Picks::Physical { candidates },
        );
        if let Some(stages) = stage.candidates {
            let c = buf.candidates.as_ref().expect("producer");
            let mut enc = TemplateArgBuilder::with_capacity(4);
            enc.push_view("scores", &buf.scores, false);
            enc.push_dynamic_tensor(
                "complete",
                DynamicTensorSlot::HistoryComplete(planes.block_domain),
                false,
            );
            enc.push_view("blocks", &c.scores, true);
            enc.push_view("lists", &c.lists, true);
            bind_node_args(nodes, stages.blocks, enc);
            let mut enc = TemplateArgBuilder::with_capacity(5);
            enc.push_dim("TB", c.scores.extents()[1]);
            enc.push_view("scores", &c.scores, false);
            // lists bounds the reduction to visible blocks. complete <= K implies
            // that every block fits, so the dense path still enumerates all of them.
            enc.push_dynamic_tensor(
                "complete",
                DynamicTensorSlot::HistoryComplete(planes.block_domain),
                false,
            );
            enc.push_view("spans", &c.lists, false);
            enc.push_view("selected", &c.blocks, true);
            bind_node_args(nodes, stages.topk, enc);
            let mut enc = TemplateArgBuilder::with_capacity(5);
            enc.push_dim("NB", c.scores.extents()[1]);
            enc.push_dim("TB", planes.keys.extents()[0]);
            enc.push_view("blocks", &c.blocks, false);
            enc.push_dynamic_tensor(
                "spans",
                DynamicTensorSlot::HistoryVisible(planes.block_domain),
                false,
            );
            enc.push_view("pool", &c.pool, true);
            bind_node_args(nodes, stages.rows, enc);
        }
    } else {
        let active_m = buf.picks.extents()[0];
        let tile_rows = buf.tile_rows;
        let slice_err = |err: String| StepGraphError::DispatchFailed(err);
        for chunk in 0..chunks {
            let cn = stage.chunk_nodes(chunk, chunks);
            let start = (u64::from(chunk) * tile_rows).min(active_m);
            let end = (start + tile_rows).min(active_m);
            let len = end - start;
            let q_c = buf.query_3d.slice_rows(start, len).map_err(slice_err)?;
            let hw_c = buf
                .head_weights
                .as_ref()
                .map(|t| t.slice_rows(start, len).map_err(slice_err))
                .transpose()?;
            let coords_c = scratch.coordinates.slice_rows(start, len).map_err(slice_err)?;
            let scores_c = buf.scores.slice_rows(0, len).map_err(slice_err)?;
            let picks_c = buf.picks.slice_rows(start, len).map_err(slice_err)?;
            let cand_in_c = candidates
                .map(|t| t.slice_rows(start, len).map_err(slice_err))
                .transpose()?;
            score_slice(
                nodes,
                cn.score,
                cn.topk,
                idx,
                &q_c,
                query_norm.map(|w| w.values.tensor()),
                hw_c.as_ref(),
                rot,
                &coords_c,
                &planes.keys,
                planes.block_domain,
                Some((start, len)),
                planes.block_slab_rows,
                indexer.scale as f32,
                query_eps,
                &scores_c,
                &picks_c,
                Picks::Physical {
                    candidates: cand_in_c.as_ref(),
                },
            );
            if let Some(stages) = cn.candidates {
                let c = buf.candidates.as_ref().expect("producer");
                let c_scores_c = c.scores.slice_rows(0, len).map_err(slice_err)?;
                let c_lists_c = c.lists.slice_rows(0, len).map_err(slice_err)?;
                let c_blocks_c = c.blocks.slice_rows(0, len).map_err(slice_err)?;
                let c_pool_c = c.pool.slice_rows(start, len).map_err(slice_err)?;
                let complete_slot = DynamicTensorSlot::HistoryCompleteSlice {
                    domain: planes.block_domain,
                    start,
                    len,
                };
                let visible_slot = DynamicTensorSlot::HistoryVisibleSlice {
                    domain: planes.block_domain,
                    start,
                    len,
                };
                let mut enc = TemplateArgBuilder::with_capacity(4);
                enc.push_view("scores", &scores_c, false);
                enc.push_dynamic_tensor("complete", complete_slot, false);
                enc.push_view("blocks", &c_scores_c, true);
                enc.push_view("lists", &c_lists_c, true);
                bind_node_args(nodes, stages.blocks, enc);
                let mut enc = TemplateArgBuilder::with_capacity(5);
                enc.push_dim("TB", c_scores_c.extents()[1]);
                enc.push_view("scores", &c_scores_c, false);
                enc.push_dynamic_tensor("complete", complete_slot, false);
                enc.push_view("spans", &c_lists_c, false);
                enc.push_view("selected", &c_blocks_c, true);
                bind_node_args(nodes, stages.topk, enc);
                let mut enc = TemplateArgBuilder::with_capacity(5);
                enc.push_dim("NB", c_scores_c.extents()[1]);
                enc.push_dim("TB", planes.keys.extents()[0]);
                enc.push_view("blocks", &c_blocks_c, false);
                enc.push_dynamic_tensor("spans", visible_slot, false);
                enc.push_view("pool", &c_pool_c, true);
                bind_node_args(nodes, stages.rows, enc);
            }
        }
    }
    Ok(())
}

// Only dimensions fixed by the operator are declared here. Actual plane
// extents and per-dispatch spans come from the observed history owner.
#[allow(clippy::too_many_arguments)]
pub(in crate::programs::decoder::bind) fn register(
    region: &RegionEntries<'_>,
    stage: compiled_ops::PickedStageNodes,
    binding: &crate::AttentionBinding,
    plan: &TargetProgramPlan,
    block: usize,
    context: u64,
    row_class: RowClass,
    act: Element,
    has_norm: bool,
    precision: &PrecisionContract,
    metadata: impl Fn(WeightKind) -> Result<(bool, bool), StepGraphError>,
    mut set: impl FnMut(StepNodeId, RegionEntrySourceSpec) -> Result<(), StepGraphError>,
) -> Result<(), StepGraphError> {
    use compiled_ops::PickedPoolSpec;
    let specs = compiled_ops::picked_specs(binding, has_norm, precision.clone())
        .map_err(|err| StepGraphError::DispatchFailed(err.into()))?
        .expect("producer has typed entries");
    let d = picked_dims(plan, block, context)
        .map_err(StepGraphError::DispatchFailed)?
        .expect("producer dimensions");
    let pairs = binding.shape.widths.rotary_pairs;
    let idx = d.indexer;
    let width = binding.shape.widths.width;
    let tail = idx.width - 2 * pairs;
    let declare =
        |mut entry: RegionEntrySourceSpec, dims: &[(&str, u64)]| -> Result<_, StepGraphError> {
            for &(name, value) in dims {
                let value = u32::try_from(value).map_err(|_| {
                    StepGraphError::DispatchFailed(format!("block {block}: {name} exceeds u32"))
                })?;
                entry.bindings.known_dims.insert(name.into(), value);
            }
            Ok(entry)
        };
    // Index projections use Q and G because only the four main projection
    // slots carry per-weight scale and magnitude witnesses.
    let project = |mut spec: entries::attention_project::Spec,
                   role: WeightKind|
     -> Result<_, StepGraphError> {
        if spec.has_query_weight {
            (spec.has_query_scale, spec.has_query_bound) = metadata(role)?;
        }
        if spec.has_gate_weight {
            (spec.has_gate_scale, spec.has_gate_bound) = metadata(WeightKind::PooledProjection)?;
        }
        Ok(region.bound_entry::<entries::attention_project::Entry>(
            &spec,
            Vec::new(),
        ))
    };
    set(stage.query, project(specs.query, WeightKind::IndexerQuery)?)?;
    if let Some(heads) = stage.heads {
        set(
            heads,
            project(
                specs.heads.expect("head weights"),
                WeightKind::IndexerHeadWeights,
            )?,
        )?;
    }
    if let Some(owner) = stage.own {
        let spec = specs.own.expect("pooled row owner");
        set(
            owner.project,
            project(spec.project, WeightKind::PooledGate)?,
        )?;
        let pool = match spec.pool {
            PickedPoolSpec::Identity(s) => {
                region.bound_entry::<entries::pool_identity::Entry>(&s, Vec::new())
            }
            PickedPoolSpec::Rows(s) => {
                let channels = 1 + u64::from(s.has_g);
                declare(
                    region.bound_entry::<entries::pool_rows::Entry>(&s, Vec::new()),
                    &[("C", channels)],
                )?
            }
        };
        set(owner.pool, declare(pool, &[("W", width), ("P", pairs)])?)?;
        set(
            owner.key_project,
            project(spec.key_project, WeightKind::IndexerKey)?,
        )?;
        set(
            owner.keys,
            declare(
                region.bound_entry::<entries::indexer_keys::Entry>(
                    &spec.keys,
                    Vec::new(),
                ),
                &[("P", pairs), ("S", tail)],
            )?,
        )?;
    }
    let (_, chunks) = crate::programs::decoder::bind::picked::tile_geometry(&d, row_class, act);
    let topk = |spec: &entries::rows_topk::Spec, n| {
        declare(
            region.bound_entry::<entries::rows_topk::Entry>(spec, Vec::new()),
            &[("N", n)],
        )
    };
    for chunk in 0..chunks {
        let cn = stage.chunk_nodes(chunk, chunks);
        let score = region.bound_entry::<entries::indexer_score::Entry>(
            &specs.score,
            Vec::new(),
        );
        set(
            cn.score,
            declare(
                score,
                &[("P", pairs), ("S", tail), ("H", idx.heads), ("N", d.scores)],
            )?,
        )?;
        set(cn.topk, topk(&specs.topk, d.scores)?)?;
        if let Some(c) = cn.candidates {
            let s = specs.candidates.as_ref().expect("producer emits candidate list");
            set(
                c.blocks,
                declare(
                    region.bound_entry::<entries::candidate_blocks::Entry>(
                        &s.blocks,
                        Vec::new(),
                    ),
                    &[("N", d.scores), ("NB", d.blocks)],
                )?,
            )?;
            set(c.topk, topk(&s.topk, d.blocks)?)?;
            set(
                c.rows,
                declare(
                    region.bound_entry::<entries::candidate_rows::Entry>(
                        &s.rows,
                        Vec::new(),
                    ),
                    &[("NB", d.blocks)],
                )?,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::{CandidatesBinding, IndexerBinding, RoundingArgs};
    use magnitude_family_contracts::IndexerInput;

    #[test]
    fn picked_topk_keeps_physical_indices_and_restricted_spans() {
        let rot = RotaryBuffers {
            components: Shape(vec![4]),
            frequencies: Shape(vec![4]),
            amplitudes: Shape(vec![4]),
        };
        let indexer = IndexerBinding {
            input: IndexerInput::QueryRank,
            heads: 2,
            width: 32,
            top: 3,
            query_norm: 0,
            query: Element::f32(),
            head_weights: None,
            candidates: CandidatesBinding::All,
            query_rounding: RoundingArgs::NONE,
            key_rounding: RoundingArgs::NONE,
        };
        let candidates = Shape(vec![2, 7]);
        let run = |kind| {
            let mut nodes = Vec::new();
            score(
                &mut nodes,
                StepNodeId(0),
                StepNodeId(1),
                indexer,
                &Shape(vec![2, 2, 32]),
                None,
                None,
                &rot,
                &Shape(vec![2, 4]),
                &Shape(vec![19, 32]),
                5,
                4,
                1.,
                1e-6,
                &Shape(vec![2, 11]),
                &Shape(vec![2, 3]),
                kind,
            );
            nodes
        };
        fn arg<'a>(node: &'a BoundNodeArgs, name: &str) -> &'a BoundArgTemplate {
            node.args.iter().find(|arg| arg.arg_name() == name).unwrap()
        }
        let units = run(Picks::Units);
        let physical = run(Picks::Physical { candidates: None });
        let restricted = run(Picks::Physical {
            candidates: Some(&candidates),
        });
        assert!(matches!(
            arg(&units[1], "spans"),
            BoundArgTemplate::DynamicTensor {
                slot: DynamicTensorSlot::HistoryUnitRanges(5),
                ..
            }
        ));
        assert!(matches!(
            arg(&units[1], "TB"),
            BoundArgTemplate::StaticDim { value: 20, .. }
        ));
        for (full, filtered) in physical.iter().zip(&restricted) {
            assert!(matches!(
                arg(full, "spans"),
                BoundArgTemplate::DynamicTensor {
                    slot: DynamicTensorSlot::HistoryVisible(5),
                    ..
                }
            ));
            assert!(
                matches!(arg(filtered,"spans"),BoundArgTemplate::ElidedShape{shape,..} if shape.as_slice() == candidates.extents())
            );
        }
        for picker in [&physical[1], &restricted[1]] {
            assert!(matches!(
                arg(picker, "TB"),
                BoundArgTemplate::StaticDim { value: 19, .. }
            ));
            assert!(matches!(
                arg(picker, "complete"),
                BoundArgTemplate::DynamicTensor {
                    slot: DynamicTensorSlot::HistoryComplete(5),
                    ..
                }
            ));
        }
    }
}
