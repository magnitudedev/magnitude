use super::*;
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct HistoryShapes {
    pub(super) domain: usize,
    pub(super) slab_rows: u32,
    pub(super) key: Shape,
    pub(super) value: Option<Shape>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct AttentionShapes {
    pub(super) history: HistoryShapes,
    pub(super) index: Option<SelectionPlanes<Shape>>,
    pub(super) rotary: RotaryBuffers<Shape>,
}

/// Physical views used by the parameter resolver. This key owns no mutable
/// backing or generations. Issue revalidates the backing and both KV planes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::programs::decoder) struct StateShapes {
    pub(super) blocks: Vec<Option<AttentionShapes>>,
    arenas: Vec<Shape>,
    pub(super) ngram: Vec<Option<NGramArenaViews<Shape>>>,
    pub(super) slab_banks: u32,
}

pub(super) fn history<'a>(
    state: &'a StateBindings,
    kv_index: &KvPlaneIndex,
    block_idx: usize,
    binding: crate::AttentionBinding,
) -> Result<(KvHistoryBinding<'a>, Option<KvHistoryBinding<'a>>), StepGraphError> {
    let layer = LayerRef::Target(block_idx as u32);
    let hk_binding = kv_index
        .kv_history(
            &state.kv_planes,
            layer,
            VectorKind::Key,
            binding.history.key,
        )
        .ok_or_else(|| {
            StepGraphError::DispatchFailed(format!(
                "missing KV Key plane(s) for block {block_idx} codec {:?}",
                binding.history.key
            ))
        })?;
    let hv_binding = if binding.shape.form.stored_key() {
        None
    } else {
        let HistoryValue::Own { codec: v_codec, .. } = binding.history.value else {
            return Err(StepGraphError::DispatchFailed(format!(
                "unexpected KV Value history {:?} for block {block_idx}",
                binding.history.value
            )));
        };
        Some(
            kv_index
                .kv_history(&state.kv_planes, layer, VectorKind::Value, v_codec)
                .ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "missing KV Value plane(s) for block {block_idx} codec {v_codec:?}"
                    ))
                })?,
        )
    };

    Ok((hk_binding, hv_binding))
}

impl StateShapes {
    pub(in crate::programs::decoder) fn observe(
        source: crate::programs::decoder::StepStateSource<'_>,
        plan: &TargetProgramPlan,
        decoder: &Decoder,
    ) -> Result<Self, String> {
        use crate::programs::decoder::StepStateSource;
        let direct;
        let (state, index, views, ngram) = match source {
            StepStateSource::Cached(c) => (&c.bindings, &c.kv_index, &c.indexer_planes, &c.ngram_arenas),
            StepStateSource::Direct(state) => {
                let index = KvPlaneIndex::from_planes(&state.kv_planes);
                let views = state.selection_views(decoder, &index)?;
                direct = (index, views, state.ngram_arena_views(decoder)?);
                (state, &direct.0, &direct.1, &direct.2)
            }
        };
        let shape = |t: &Tensor| Shape(t.extents().to_vec());
        let primary = |p: KvHistoryBinding<'_>| match p {
            KvHistoryBinding::Dense(p) | KvHistoryBinding::Affine { codes: p, .. } => {
                shape(p.binding.tensor())
            }
        };
        let mut blocks = Vec::with_capacity(plan.blocks().len());
        for (i, slot) in plan.blocks().iter().enumerate() {
            let MixerProgramSlot::Attention(binding) = slot.mixer() else {
                blocks.push(None);
                continue;
            };
            let (key, value) = history(state, index, i, binding).map_err(|e| format!("{e:?}"))?;
            let Operator::Attention(contract) = &decoder.blocks[i].sublayers[0].op else {
                return Err(format!("attention block {i} has no attention contract"));
            };
            let pairs =
                crate::operators::attention::rotary_components(&contract.rotary)?.len() as u64;
            blocks.push(Some(AttentionShapes {
                history: HistoryShapes {
                    domain: key.domain().0,
                    slab_rows: key.slab_rows(),
                    key: primary(key),
                    value: value.map(primary),
                },
                index: views[i].as_ref().map(|v| v.project(shape)),
                rotary: RotaryBuffers {
                    components: Shape(vec![pairs]),
                    frequencies: Shape(vec![pairs]),
                    amplitudes: Shape(vec![pairs]),
                },
            }));
        }
        Ok(Self {
            blocks,
            arenas: state
                .recurrent_arenas
                .iter()
                .map(|a| shape(a.binding.tensor()))
                .collect(),
            slab_banks: state.recurrent_slab_banks,
            ngram: ngram
                .iter()
                .map(|item| {
                    item.as_ref().map(|view| NGramArenaViews {
                        token_window: shape(&view.token_window),
                        conv_window: view.conv_window.as_ref().map(shape),
                    })
                })
                .collect(),
        })
    }

    #[cfg(test)]
    pub(in crate::programs::decoder) fn dense_attention_block0(
        capacity: u64,
        kv_heads: u64,
        width: u64,
        rotary_pairs: u64,
    ) -> Self {
        Self {
            blocks: vec![Some(AttentionShapes {
                history: HistoryShapes {
                    domain: 0,
                    slab_rows: capacity as u32,
                    key: Shape(vec![capacity, kv_heads, width]),
                    value: Some(Shape(vec![capacity, kv_heads, width])),
                },
                index: None,
                rotary: RotaryBuffers {
                    components: Shape(vec![rotary_pairs]),
                    frequencies: Shape(vec![rotary_pairs]),
                    amplitudes: Shape(vec![rotary_pairs]),
                },
            })],
            arenas: Vec::new(),
            ngram: vec![None],
            slab_banks: 1,
        }
    }

    pub(in crate::programs::decoder) fn domain(&self, block: usize) -> Option<usize> {
        Some(self.blocks.get(block)?.as_ref()?.history.domain)
    }

    pub(in crate::programs::decoder) fn digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        let mut record = |values: &[u64]| {
            hash.update((values.len() as u64).to_le_bytes());
            for n in values {
                hash.update(n.to_le_bytes());
            }
        };
        record(&[
            self.slab_banks as u64,
            self.arenas.len() as u64,
            self.blocks.len() as u64,
            self.ngram.len() as u64,
        ]);
        for arena in &self.arenas {
            record(&arena.0);
        }
        for view in &self.ngram {
            let Some(view) = view else {
                record(&[]);
                continue;
            };
            record(&[view.conv_window.is_some() as u64]);
            record(&view.token_window.0);
            if let Some(conv) = &view.conv_window {
                record(&conv.0);
            }
        }
        for block in &self.blocks {
            let Some(block) = block else {
                record(&[]);
                continue;
            };
            let h = &block.history;
            record(&[
                h.domain as u64,
                h.slab_rows as u64,
                h.value.is_some() as u64,
                block.index.is_some() as u64,
            ]);
            record(&h.key.0);
            if let Some(value) = &h.value {
                record(&value.0);
            }
            record(&block.rotary.components.0);
            record(&block.rotary.frequencies.0);
            record(&block.rotary.amplitudes.0);
            match &block.index {
                None => {}
                Some(SelectionPlanes::Units(v)) => {
                    record(&[
                        0,
                        v.window_domain as u64,
                        v.block_domain as u64,
                        v.window_slab_rows as u64,
                        v.block_slab_rows as u64,
                    ]);
                    record(&v.window_keys_3d.0);
                    record(&v.window_coords.0);
                    record(&v.block_keys.0);
                }
                Some(SelectionPlanes::Picked(p)) => {
                    record(&[
                        1,
                        p.owner as u64,
                        p.part as u64,
                        p.picker as u64,
                        p.picker_part,
                        p.candidate_producer.map_or(u64::MAX, u64::from),
                        p.block_domain as u64,
                        p.block_slab_rows as u64,
                        p.window.is_some() as u64,
                    ]);
                    record(&p.rows.0);
                    record(&p.block_rows.0);
                    record(&p.keys.0);
                    if let Some(w) = &p.window {
                        record(&[w.domain as u64, w.slab_rows as u64]);
                        record(&w.projections.0);
                        record(&w.coords.0);
                    }
                }
            }
        }
        hash.finalize().into()
    }

    pub(super) fn arena(&self, slot: usize) -> Option<&[u64]> {
        self.arenas.get(slot).map(|s| s.0.as_slice())
    }
}

#[derive(Clone, Copy)]
pub(in crate::programs::decoder::bind) enum StateSource<'a> {
    Shapes(&'a StateShapes),
    Live {
        state: &'a StateBindings,
        kv_index: &'a KvPlaneIndex,
        rotary: &'a [Option<RotaryBuffers>],
        indexer_planes: &'a [Option<SelectionPlanes>],
    },
}

impl StateSource<'_> {
    pub(super) fn push_arena(
        self,
        enc: &mut TemplateArgBuilder,
        name: &'static str,
        slot: usize,
    ) -> Result<(), StepGraphError> {
        let missing = || StepGraphError::DispatchFailed(format!("missing {name} arena {slot}"));
        match self {
            Self::Shapes(s) => {
                enc.push_tensor_or_elided(name, None, s.arena(slot).ok_or_else(missing)?, true)
            }
            Self::Live { state, .. } => enc.push_tensor(
                name,
                state
                    .recurrent_arena(slot)
                    .ok_or_else(missing)?
                    .binding
                    .tensor(),
                true,
            ),
        }
        Ok(())
    }

    pub(super) fn slab_banks(self) -> u32 {
        match self {
            Self::Shapes(s) => s.slab_banks,
            Self::Live { state, .. } => state.recurrent_slab_banks,
        }
    }
}

impl StateSource<'_> {
    pub(super) fn arena_shape(&self, slot: usize) -> Option<&[u64]> {
        match self {
            Self::Shapes(s) => s.arena(slot),
            Self::Live { state, .. } => {
                Some(state.recurrent_arena(slot)?.binding.tensor().extents())
            }
        }
    }

    pub(super) fn push_window(
        self,
        enc: &mut TemplateArgBuilder,
        win_idx: usize,
    ) -> Result<(), StepGraphError> {
        enc.push_dynamic_tensor("segments", DynamicTensorSlot::RecurrentSegments, false);
        enc.push_dynamic_tensor("stop", DynamicTensorSlot::RecurrentStop, false);
        enc.push_dynamic_tensor(
            "previous_bank",
            DynamicTensorSlot::RecurrentPreviousBank,
            false,
        );
        enc.push_dynamic_tensor(
            "previous_tape",
            DynamicTensorSlot::RecurrentPreviousTape,
            false,
        );
        enc.push_dynamic_tensor(
            "following_bank",
            DynamicTensorSlot::RecurrentFollowingBank,
            false,
        );
        self.push_arena(enc, "window", win_idx)
    }
}
// Each segment couples the projection weight with its sole destination.
// Spell zero-width absent dimensions even on indexer-only launches.
pub(super) fn projection<T: TemplateView>(
    hidden: &T,
    input_norm: Option<&WeightBinding>,
    mixer_eps: f32,
    segments: [Option<(&WeightBinding, &T)>; 6],
) -> TemplateArgBuilder {
    let mut enc = TemplateArgBuilder::with_capacity(29);
    let ports = [
        ("Q", "query_weight", "query_out"),
        ("GR", "gate_weight", "gate_out"),
        ("K", "key_weight", "key_out"),
        ("V", "value_weight", "value_out"),
        ("IQ", "indexer_query_weight", "indexer_query_out"),
        ("IK", "indexer_key_weight", "indexer_key_out"),
    ];
    for ((dim, _, _), segment) in ports.into_iter().zip(segments) {
        enc.push_dim(dim, segment.map_or(0, |(_, dst)| dst.extents()[1]));
    }
    enc.push_view("hidden", hidden, false);
    enc.push_opt_tensor("input_norm", input_norm.map(|w| w.values.tensor()), false);
    for ((_, name, _), segment) in ports.into_iter().zip(segments) {
        enc.push_opt_tensor(name, segment.map(|(w, _)| w.values.tensor()), false);
    }
    for (name, segment) in ["query_scale", "gate_scale", "key_scale", "value_scale"]
        .into_iter().zip(segments)
    {
        let scale = segment.and_then(|(w, _)| w.scale.as_ref());
        enc.push_opt_tensor(name, scale.map(|s| s.tensor()), false);
    }
    for (name, segment) in ["query_bound", "gate_bound", "key_bound", "value_bound"]
        .into_iter().zip(segments)
    {
        let bound = segment.and_then(|(w, _)| w.bound.as_ref());
        enc.push_opt_tensor(name, bound.map(|b| b.tensor()), false);
    }
    enc.push_scalar_f32("eps", mixer_eps);
    for ((_, _, name), segment) in ports.into_iter().zip(segments) {
        enc.push_opt_view(name, segment.map(|(_, dst)| dst), true);
    }
    enc
}

/// The operator graph chooses whether a tail reads a separate projection
/// or the result of an ordinary residual output.
pub(super) enum Output {
    Projection {
        tail: SublayerTail,
        node: Option<StepNodeId>,
    },
    Residual {
        node: Option<StepNodeId>,
    },
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_output<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    block_idx: usize,
    mut hidden_is_a: bool,
    has_streams: bool,
    form: &OutputForm,
    output: StepNodeId,
    kind: WeightKind,
    gated: &T,
    flattened: &T,
    mode: Output,
) -> Result<bool, StepGraphError> {
    let active = |a: bool| {
        if a {
            &scratch.hidden_a
        } else {
            &scratch.hidden_b
        }
    };
    let out_w = require_weight(weights, block_idx, 0, kind)?;
    let scale = out_w.scale.as_ref().map(|s| s.tensor());
    let bound = out_w.bound.as_ref().map(|b| b.tensor());
    let separate = matches!(
        mode,
        Output::Projection {
            tail: SublayerTail::PostNorm { .. } | SublayerTail::GatedPostNorm { .. },
            ..
        }
    );
    if has_streams || separate {
        let role = WeightRole {
            scope: WeightScope::TargetSublayer(SublayerIndex {
                block: block_idx as u32,
                sublayer: 0,
            }),
            kind,
        };
        let target = if separate {
            &scratch.tail_proj_3d
        } else {
            &scratch
                .streams
                .as_ref()
                .ok_or_else(|| StepGraphError::DispatchFailed("missing streams scratch".into()))?
                .mixer_proj_3d
        };
        let mut enc = TemplateArgBuilder::with_capacity(5);
        enc.push_view("source", flattened, false);
        enc.push_tensor("weight", require_stream_view(weights, role)?, false);
        enc.push_opt_tensor("weight_scale", scale, false);
        enc.push_opt_tensor("weight_bound", bound, false);
        enc.push_view("out", target, true);
        bind_node_args(nodes, output, enc);
    } else {
        let mut enc = TemplateArgBuilder::with_capacity(6);
        enc.push_view("hidden", active(hidden_is_a), false);
        enc.push_view("gated", gated, false);
        enc.push_tensor("output_weight", out_w.values.tensor(), false);
        enc.push_opt_tensor("output_scale", scale, false);
        enc.push_opt_tensor("output_bound", bound, false);
        enc.push_view("out", active(!hidden_is_a), true);
        bind_node_args(nodes, output, enc);
        if !layout.reduces_into_residual(output) {
            hidden_is_a = !hidden_is_a;
        }
    }
    let (node, gated_tail) = match mode {
        Output::Projection {
            tail: SublayerTail::Residual,
            ..
        }
        | Output::Residual { node: None } => return Ok(hidden_is_a),
        Output::Projection { tail, node } => (
            node.ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "missing projection tail for block {block_idx}"
                ))
            })?,
            matches!(tail, SublayerTail::GatedPostNorm { .. }),
        ),
        Output::Residual { node: Some(node) } => (
            node,
            match form {
                OutputForm::PostNorm(_) | OutputForm::ScaledPostNorm { .. } => false,
                OutputForm::GatedPostNorm { .. } => true,
                _ => {
                    return Err(StepGraphError::DispatchFailed(format!(
                        "unexpected residual tail for block {block_idx}"
                    )));
                }
            },
        ),
    };
    let post_norm = require_weight(weights, block_idx, 0, WeightKind::PostNorm)?;
    let mut enc = TemplateArgBuilder::with_capacity(7);
    enc.push_view("residual", active(hidden_is_a), false);
    enc.push_view(
        "projected",
        if separate {
            &scratch.tail_proj_f32
        } else {
            active(hidden_is_a)
        },
        false,
    );
    enc.push_tensor("norm", post_norm.values.tensor(), false);
    if gated_tail {
        let gate = require_weight(weights, block_idx, 0, WeightKind::ResidualScale)?;
        enc.push_tensor("gate", gate.values.tensor(), false);
    }
    enc.push_view("out_rows", &scratch.identity_rows, false);
    enc.push_scalar_f32("eps", output_norm_eps(form));
    if !gated_tail {
        let scale = if matches!(form, OutputForm::ScaledPostNorm { .. }) {
            T::layer_scale(weights, block_idx, 0)?
        } else {
            Some(1.0)
        };
        if let Some(scale) = scale {
            enc.push_scalar_f32("scale", scale);
        }
    }
    enc.push_view("out", active(!hidden_is_a), true);
    bind_node_args(nodes, node, enc);
    Ok(!hidden_is_a)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_companions_follow_each_projection_role() {
        let weight = |storage| RegionWeight {
            element: Element::stored(storage, seismic::Layout::Rows32).unwrap(),
            scaled: false,
            bounded: true,
        };
        let qkv = weight("q6k");
        let gate = weight("q5k");
        let a = Element::bf16();
        let exact = PrecisionContract::Exact;
        let binding = crate::RecurrentBinding {
            key_heads: 16,
            value_heads: 32,
            grouped: false,
            width: 128,
            convolution_width: 4,
            decay_width: 1,
            key_norm_epsilon: 1.0e-6_f32.to_bits(),
            gate_function: 0,
            norm: a,
            qkv: qkv.element,
            gate: gate.element,
            alpha: a,
            beta: a,
            recurrent_norm: a,
            output: gate.element,
            activation: a,
            form: crate::RecurrentForm::PerHead,
        };
        let spec = qkv.gated_delta_project(
            &gate,
            compiled_ops::gated_delta_project_spec(&binding, true, exact.clone()),
        );
        use entries::gated_delta_project::Entry;
        let resolve = |q, g| {
            seismic::kernel::resolve_entry_shapes(
                Entry::SOURCE_MODULE,
                Entry::ENTRY_NAME,
                &Entry::encode_spec(&spec),
                &exact,
                &[
                    ("hidden", &[1, 1, 2560]),
                    ("input_norm", &[2560]),
                    ("qkv_weight", &[8192, 2560]),
                    ("gate_weight", &[4096, 2560]),
                    ("alpha_weight", &[32, 2560]),
                    ("beta_weight", &[32, 2560]),
                    ("qkv_bound", &[q]),
                    ("gate_bound", &[g]),
                    ("out", &[1, 12352]),
                ],
                &[("NK", 16), ("W", 128)],
            )
        };
        resolve(160, 80).unwrap();
        assert!(resolve(80, 160).is_err());

        let mut down = gate;
        let spec = down.dense_output(a, true, exact.clone());
        assert!(spec.has_down_bound && spec.has_inject && !spec.has_down_scale);
        assert!(down.project_rows(a, Element::f32(), exact.clone()).has_weight_bound);
        // A compatible representation can also be loaded without an import witness.
        down.bounded = false;
        assert!(!down.dense_output(a, false, exact).has_down_bound);
    }

    #[test]
    fn mixed_attention_bounds_match_each_resident_run() {
        use entries::attention_project::{Entry, ProjectMode, Spec};
        let q5 = Element::stored("q5k", seismic::Layout::Rows32).unwrap();
        let q6 = Element::stored("q6k", seismic::Layout::Rows32).unwrap();
        let a = Element::bf16();
        let exact = PrecisionContract::Exact;
        let spec = Spec {
            mode: ProjectMode::Full,
            a,
            nw: a,
            y: a,
            iy: a,
            qw: q5,
            gw: q5,
            kw: q5,
            vw: q6,
            iqw: q5,
            ikw: q5,
            has_input_norm: true,
            has_query_weight: true,
            has_gate_weight: false,
            has_key_weight: true,
            has_value_weight: true,
            has_indexer_query_weight: false,
            has_indexer_key_weight: false,
            has_query_scale: false,
            has_gate_scale: false,
            has_key_scale: false,
            has_value_scale: false,
            has_query_bound: true,
            has_gate_bound: false,
            has_key_bound: true,
            has_value_bound: true,
            has_query_out: true,
            has_gate_out: false,
            has_key_out: true,
            has_value_out: true,
            has_indexer_query_out: false,
            has_indexer_key_out: false,
            precision: exact.clone(),
        };
        let resolve = |q, k, v| {
            seismic::kernel::resolve_entry_shapes(
                Entry::SOURCE_MODULE,
                Entry::ENTRY_NAME,
                &Entry::encode_spec(&spec),
                &exact,
                &[
                    ("hidden", &[1, 2560]),
                    ("input_norm", &[2560]),
                    ("query_weight", &[8192, 2560]),
                    ("key_weight", &[1024, 2560]),
                    ("value_weight", &[1024, 2560]),
                    ("query_bound", &[q]),
                    ("key_bound", &[k]),
                    ("value_bound", &[v]),
                    ("query_out", &[1, 8192]),
                    ("key_out", &[1, 1024]),
                    ("value_out", &[1, 1024]),
                ],
                &[],
            )
        };
        resolve(80, 80, 160).unwrap();
        assert!(resolve(80, 80, 80).is_err());
        assert!(resolve(160, 80, 160).is_err());
        assert!(resolve(80, 160, 160).is_err());
    }

    #[test]
    fn recurrent_shapes_derive_tape_and_groups_before_fusion() {
        let state = StateShapes {
            blocks: vec![],
            arenas: vec![
                Shape(vec![6, 10, 32]),
                Shape(vec![6, 10, 256]),
                Shape(vec![6, 4, 32, 32]),
                Shape(vec![6, 7, 196]),
                Shape(vec![6, 7, 320]),
            ],
            ngram: vec![],
            slab_banks: 2,
        };
        let source = StateSource::Shapes(&state);
        let controls =
            |enc: &mut TemplateArgBuilder, window| source.push_window(enc, window).unwrap();
        fn views(enc: &TemplateArgBuilder) -> Vec<(&str, &[u64])> {
            enc.args
                .iter()
                .map(|arg| {
                    let shape: &[u64] = match arg {
                        BoundArgTemplate::DynamicTensor { .. } => &[2],
                        BoundArgTemplate::ElidedShape { shape, .. } => shape.as_slice(),
                        _ => panic!("shape projection must have no device views"),
                    };
                    (arg.arg_name(), shape)
                })
                .collect()
        }
        let mut sc = TemplateArgBuilder::with_capacity(6);
        controls(&mut sc, 0);
        let mut short = views(&sc);
        short.extend([
            ("projection", &[5u64, 64][..]),
            ("convolution", &[32u64, 4][..]),
            ("out", &[5u64, 32][..]),
        ]);
        let exact = PrecisionContract::Exact;
        let dims = seismic::kernel::resolve_entry_shapes(
            entries::short_conv_rows::Entry::SOURCE_MODULE,
            entries::short_conv_rows::Entry::ENTRY_NAME,
            &entries::short_conv_rows::Entry::encode_spec(&entries::short_conv_rows::Spec {
                a: Element::f32(),
                precision: exact.clone(),
            }),
            &exact,
            &short,
            &[],
        )
        .unwrap()
        .known_dims;
        assert_eq!(
            [dims["M"], dims["B"], dims["S"], dims["CH"], dims["T"]],
            [5, 2, 6, 32, 7]
        );

        // Two key heads, four value heads and a full decay vector per
        // value head. The tape carries U, K and decay for every token.
        let mut kda = TemplateArgBuilder::with_capacity(8);
        controls(&mut kda, 1);
        source.push_arena(&mut kda, "delta", 2).unwrap();
        source.push_arena(&mut kda, "tape", 4).unwrap();
        let mut delta = views(&kda);
        delta.extend([
            ("projection", &[5u64, 256][..]),
            ("beta", &[5u64, 4][..]),
            ("gate", &[5u64, 4, 32][..]),
            ("decay", &[5u64, 4, 32][..]),
            ("convolution", &[256u64, 4][..]),
            ("rate", &[4u64][..]),
            ("time_bias", &[4u64, 32][..]),
            ("recurrent_norm", &[32u64][..]),
            ("out", &[5u64, 4, 32][..]),
        ]);
        let resolve_delta = |views: &[(&str, &[u64])]| {
            seismic::kernel::resolve_entry_shapes(
                entries::kimi_delta::Entry::SOURCE_MODULE,
                entries::kimi_delta::Entry::ENTRY_NAME,
                &entries::kimi_delta::Entry::encode_spec(&entries::kimi_delta::Spec {
                    grouped: true,
                    gate_fn: entries::kimi_delta::GateFunction::Sigmoid,
                    a: Element::f32(),
                    rn: Element::f32(),
                    precision: exact.clone(),
                }),
                &exact,
                views,
                &[("NK", 2)],
            )
        };
        let dims = resolve_delta(&delta).unwrap().known_dims;
        assert_eq!(
            [dims["M"], dims["B"], dims["S"], dims["NV"], dims["W"], dims["T"]],
            [5, 2, 6, 4, 32, 7]
        );
        delta.iter_mut().find(|(name, _)| *name == "tape").unwrap().1 = &[6, 7, 196];
        assert!(resolve_delta(&delta).is_err(), "per-head tape cannot hold vector decay");

        let mut ss = TemplateArgBuilder::with_capacity(8);
        controls(&mut ss, 1);
        source.push_arena(&mut ss, "state", 2).unwrap();
        source.push_arena(&mut ss, "tape", 3).unwrap();
        let mut space = views(&ss);
        space.extend([
            ("projection", &[5u64, 388][..]),
            ("convolution", &[256u64, 4][..]),
            ("convolution_bias", &[256u64][..]),
            ("rate", &[4u64][..]),
            ("time_bias", &[4u64][..]),
            ("skip", &[4u64][..]),
            ("out", &[5u64, 4, 32][..]),
        ]);
        let resolve = |views: &[(&str, &[u64])]| {
            seismic::kernel::resolve_entry_shapes(
                entries::state_space::Entry::SOURCE_MODULE,
                entries::state_space::Entry::ENTRY_NAME,
                &entries::state_space::Entry::encode_spec(&entries::state_space::Spec {
                    a: Element::f32(),
                    precision: exact.clone(),
                }),
                &exact,
                views,
                &[],
            )
        };
        let dims = resolve(&space).unwrap().known_dims;
        assert_eq!(
            [dims["G"], dims["N"], dims["NH"], dims["P"], dims["T"]],
            [2, 32, 4, 32, 7]
        );
        space
            .iter_mut()
            .find(|(name, _)| *name == "projection")
            .unwrap()
            .1 = &[5, 389];
        assert!(resolve(&space).is_err());
    }

    #[test]
    fn state_shape_identity_separates_history_domains_and_recurrent_views() {
        let planes = StateShapes {
            blocks: vec![Some(AttentionShapes {
                history: HistoryShapes {
                    domain: 1,
                    slab_rows: 8,
                    key: Shape(vec![32, 2, 64]),
                    value: None,
                },
                index: None,
                rotary: RotaryBuffers {
                    components: Shape(vec![16]),
                    frequencies: Shape(vec![16]),
                    amplitudes: Shape(vec![16]),
                },
            })],
            arenas: vec![Shape(vec![4, 8, 32]), Shape(vec![4, 2, 8, 8])],
            slab_banks: 2,
            ngram: vec![None],
        };
        assert_eq!(planes.domain(0), Some(1));
        let original = planes.digest();
        let mut changed = planes.clone();
        changed.blocks[0].as_mut().unwrap().history.domain = 0;
        assert_ne!(changed.digest(), original);
        let mut changed = planes.clone();
        changed.arenas[0].0.swap(1, 2);
        assert_ne!(changed.digest(), original);
        // Equal flattened dimensions with different view boundaries cannot alias.
        let mut changed = planes.clone();
        changed.arenas[0].0.push(4);
        changed.arenas[1].0.remove(0);
        assert_ne!(changed.digest(), original);
        let mut changed = planes.clone();
        changed.ngram[0] = Some(NGramArenaViews {
            token_window: Shape(vec![2, 4]),
            conv_window: None,
        });
        assert_ne!(changed.digest(), original);
        assert_eq!(planes.clone().digest(), original);
        let mut secondary = planes.clone();
        let mut picked = PickedPlanes {
            owner: 2,
            part: 1,
            picker: 4,
            picker_part: 1,
            candidate_producer: Some(2),
            block_domain: 3,
            block_slab_rows: 64,
            rows: Shape(vec![256, 1, 512]),
            block_rows: Shape(vec![256, 512]),
            keys: Shape(vec![256, 128]),
            window: None,
        };
        let mut digest = |p: &PickedPlanes<Shape>| {
            secondary.blocks[0].as_mut().unwrap().index = Some(SelectionPlanes::Picked(p.clone()));
            secondary.digest()
        };
        let owner = digest(&picked);
        picked.picker = 5;
        let reused = digest(&picked);
        assert_ne!(owner, reused);
        picked.candidate_producer = None;
        let unrestricted = digest(&picked);
        assert_ne!(reused, unrestricted);
        picked.block_slab_rows = 128;
        assert_ne!(unrestricted, digest(&picked));
    }
}
