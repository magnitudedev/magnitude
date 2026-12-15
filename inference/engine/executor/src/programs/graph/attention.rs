//! The shared attention and dense stages of draft programs. Each stage takes
//! ports from its caller's transaction so chained passes share their state
//! and no intermediates leave the step.

use super::{
    draft::{Arg, Arg::*, DraftGraph, Port},
    weights::WeightPorts,
};
use crate::{AttentionBinding, DenseBinding, SublayerTail, operators::compiled as ops};
use magnitude_family_contracts::{WeightKind, WeightRole, WeightScope};
use magnitude_kernels::entries;
use seismic::Element;

#[derive(Clone, Copy)]
pub(crate) struct Rotary {
    pub components: Port,
    pub frequencies: Port,
    pub amplitudes: Port,
}

impl Rotary {
    pub(crate) fn new(
        g: &mut DraftGraph,
        table: &magnitude_family_contracts::Rotary,
    ) -> Result<Self, String> {
        use crate::operators::attention::{
            rotary_amplitudes, rotary_components, rotary_frequencies,
        };
        let indices = rotary_components(table)?;
        let shape = [indices.len() as u64];
        Ok(Self {
            components: g.constant(
                Element::u32(),
                &shape,
                indices.into_iter().flat_map(i32::to_le_bytes).collect(),
            ),
            frequencies: g.constant(
                Element::f32(),
                &shape,
                rotary_frequencies(table)
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
            amplitudes: g.constant(
                Element::f32(),
                &shape,
                rotary_amplitudes(table)
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
        })
    }
}

#[derive(Clone)]
pub(crate) struct History {
    pub rows: u64,
    pub slab_rows: u64,
    pub k: Vec<Port>,
    pub v: Vec<Port>,
}

impl History {
    pub(crate) fn external(
        g: &mut DraftGraph,
        binding: &AttentionBinding,
        rows: u64,
        slab_rows: u64,
    ) -> Result<Self, String> {
        let mut history = Self {
            rows,
            slab_rows,
            k: Vec::new(),
            v: Vec::new(),
        };
        for plane in binding.history.planes().map_err(|e| e.to_string())? {
            match plane.vector {
                magnitude_state::VectorKind::Key => history.k.push(g.external()),
                magnitude_state::VectorKind::Value => history.v.push(g.external()),
            }
        }
        Ok(history)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AttentionControls {
    pub m: u64,
    pub segments: u64,
    pub coordinates: Port,
    pub visible: Option<Port>,
    pub fresh: Option<Port>,
    pub destinations: Port,
    pub selection: Option<Port>,
    pub softplus_gate: bool,
}

pub(crate) struct AttentionRows {
    pub m: u64,
    pub segments: u64,
    pub q: Option<Port>,
    pub gate: Option<Port>,
    pub k: Option<Port>,
    pub v: Option<Port>,
    pub coordinates: Port,
    pub visible: Option<Port>,
    pub fresh: Option<Port>,
    pub destinations: Port,
    pub selection: Option<Port>,
}

pub(crate) struct HeadNorms {
    pub query: Option<Port>,
    pub key: Option<Port>,
    pub value: Option<Port>,
    pub sinks: Option<Port>,
}

fn write_planes(planes: Vec<Port>) -> Arg {
    match planes.as_slice() {
        [] => Absent,
        [dense] => Update(*dense),
        _ => Planes(planes, true),
    }
}

fn read(port: Option<Port>) -> Arg {
    port.map_or(Absent, Read)
}

pub(crate) fn identity(g: &mut DraftGraph, m: u64) -> Port {
    let rows = u32::try_from(m).expect("draft row indices fit the index element");
    g.constant(
        Element::u32(),
        &[m],
        (0..rows).flat_map(u32::to_le_bytes).collect(),
    )
}

/// Attention after a caller-owned projection, e.g. the recurrent draft.
pub(crate) fn attend(
    g: &mut DraftGraph,
    b: &AttentionBinding,
    rows: AttentionRows,
    history: History,
    rotary: Rotary,
    norms: HeadNorms,
    eps: f32,
    scale: f32,
) -> Result<Option<Port>, String> {
    attend_rows(g, b, rows, history, rotary, norms, eps, scale, false)
}

fn attend_rows(
    g: &mut DraftGraph,
    b: &AttentionBinding,
    rows: AttentionRows,
    history: History,
    rotary: Rotary,
    norms: HeadNorms,
    eps: f32,
    scale: f32,
    softplus_gate: bool,
) -> Result<Option<Port>, String> {
    let a = b.shape.widths;
    let slab = u32::try_from(history.slab_rows.max(1)).map_err(|_| "history slab exceeds u32")?;
    let mut common = vec![
        ("M", Dim(rows.m)),
        ("KV", Dim(a.kv_heads)),
        ("T", Dim(history.rows)),
        ("P", Dim(a.rotary_pairs)),
        ("S", Dim(b.shape.static_width())),
        ("fresh_k", read(rows.k)),
        ("fresh_v", read(rows.v)),
        ("key_norm", read(norms.key)),
        ("value_norm", read(norms.value)),
        ("rotary_components", Read(rotary.components)),
        ("rotary_frequencies", Read(rotary.frequencies)),
        ("rotary_amplitudes", Read(rotary.amplitudes)),
        ("coordinates", Read(rows.coordinates)),
        ("destinations", Read(rows.destinations)),
        ("history_k", write_planes(history.k)),
        ("history_v", write_planes(history.v)),
        ("slab_rows", U32(slab)),
        ("eps", F32(eps)),
        ("block", I32(b.shape.key_rounding.block)),
        ("element", I32(b.shape.key_rounding.element)),
        ("rounding_scale", I32(b.shape.key_rounding.scale)),
        ("amax_floor", F32(b.shape.key_rounding.amax_floor())),
    ];
    let Some(q) = rows.q else {
        let mut spec = ops::attention_append_spec_from_binding(b, g.precision());
        spec.has_fresh_v = rows.v.is_some();
        g.call::<entries::attention_append::Entry>(&spec, &common)?;
        return Ok(None);
    };
    let mut spec = ops::attention_kv_spec_from_binding(b, g.precision());
    spec.has_fresh_v = rows.v.is_some();
    spec.has_key_norm = norms.key.is_some();
    spec.has_selection = rows.selection.is_some();
    if softplus_gate {
        spec.gate_fn = entries::attention_kv::GateFunction::Softplus;
    }
    let out = g.local(b.activation, &[rows.m, a.kv_heads, a.group, a.width]);
    common.extend([
        ("R", Dim(rows.segments)),
        ("G", Dim(a.group)),
        ("I", Dim(b.shape.interleaved_gate())),
        ("U", Dim(b.shape.separate_gate())),
        ("KS", Dim(0)),
        ("TS", Dim(0)),
        ("B", Dim(b.selection.map_or(0, |s| s.shape.words))),
        ("q", Read(q)),
        ("gate", read(rows.gate)),
        ("query_norm", read(norms.query)),
        ("sinks", read(norms.sinks)),
        (
            "visible",
            Read(
                rows.visible
                    .ok_or("attended rows require visible history")?,
            ),
        ),
        (
            "fresh",
            Read(rows.fresh.ok_or("attended rows require fresh ranges")?),
        ),
        ("selection", read(rows.selection)),
        ("selected", Absent),
        ("selected_rows", Absent),
        ("selected_slab_rows", U32(1)),
        (
            "block_rows",
            U32(b.selection.map_or(1, |s| s.shape.block as u32)),
        ),
        ("scale", F32(scale)),
        ("out", Write(out)),
    ]);
    g.call::<entries::attention_kv::Entry>(&spec, &common)?;
    Ok(Some(out))
}

/// Grouped projection, including the one-group matrix case. The matrix
/// view for caller-owned weights never copies their storage.
pub(crate) fn project(
    g: &mut DraftGraph,
    source: Port,
    weight: Port,
    scale: Option<Port>,
    m: u64,
    groups: u64,
    k: u64,
    n: u64,
    a: Element,
    w: Element,
    y: Element,
) -> Result<Port, String> {
    project_bound(g, source, weight, scale, None, m, groups, k, n, a, w, y)
}

pub(crate) fn project_bound(
    g: &mut DraftGraph,
    source: Port,
    weight: Port,
    scale: Option<Port>,
    bound: Option<Port>,
    m: u64,
    groups: u64,
    k: u64,
    n: u64,
    a: Element,
    w: Element,
    y: Element,
) -> Result<Port, String> {
    let source = g.view(source, a, &[m, groups, k], 0);
    let weight = g.view(weight, w, &[groups, n, k], 0);
    let out = g.local(y, &[m, groups, n]);
    let mut spec = ops::project_rows_spec(a, w, y, scale.is_some(), g.precision());
    spec.has_weight_bound = bound.is_some();
    g.call::<entries::project_rows::Entry>(
        &spec,
        &[
            ("M", Dim(m)),
            ("G", Dim(groups)),
            ("K", Dim(k)),
            ("N", Dim(n)),
            ("source", Read(source)),
            ("weight", Read(weight)),
            ("weight_scale", read(scale)),
            ("weight_bound", read(bound)),
            ("out", Write(out)),
        ],
    )?;
    Ok(g.reshape(out, &[m, groups * n]))
}

pub(crate) fn residual_tail(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    scope: WeightScope,
    tail: SublayerTail,
    hidden: Port,
    projected: Port,
    m: u64,
    d: u64,
    eps: f32,
    output_scale: Option<Port>,
) -> Result<Port, String> {
    let out = g.local(Element::f32(), &[m, d]);
    let norm = weights.weight(
        g,
        WeightRole {
            scope,
            kind: WeightKind::PostNorm,
        },
    );
    let out_rows = identity(g, m);
    let mut args = vec![
        ("M", Dim(m)),
        ("O", Dim(m)),
        ("D", Dim(d)),
        ("residual", Read(hidden)),
        ("projected", Read(projected)),
        ("norm", Read(norm)),
        ("out_rows", Read(out_rows)),
        ("eps", F32(eps)),
        ("out", Write(out)),
    ];
    match tail {
        SublayerTail::Residual => unreachable!("residual addition belongs to the projection"),
        SublayerTail::PostNorm { norm, scaled } => {
            let scale = if scaled {
                F32Binding(output_scale.ok_or("scaled draft sublayer has no scale binding")?)
            } else {
                F32(1.0)
            };
            args.push(("scale", scale));
            g.call::<entries::post_norm_residual::Entry>(
                &ops::post_norm_residual_spec(norm, g.precision()),
                &args,
            )?;
        }
        SublayerTail::GatedPostNorm { norm, gate } => {
            let gate_port = weights.weight(
                g,
                WeightRole {
                    scope,
                    kind: WeightKind::ResidualScale,
                },
            );
            args.push(("gate", Read(gate_port)));
            g.call::<entries::gated_post_norm_residual::Entry>(
                &ops::gated_post_norm_residual_spec(norm, gate, g.precision()),
                &args,
            )?;
        }
    }
    Ok(out)
}

#[derive(Clone, Copy)]
pub(crate) struct StreamResidual {
    pub streams: Port,
    pub count: u64,
    pub inject: Port,
    pub comb: Option<Port>,
}

pub(crate) fn dense_with_bounds(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    scope: WeightScope,
    b: &DenseBinding,
    hidden: Port,
    m: u64,
    d: u64,
    eps: f32,
    tail_eps: f32,
    output_scale: Option<Port>,
    bounds: [Option<Port>; 3],
) -> Result<Port, String> {
    dense_layer(
        g,
        weights,
        scope,
        b,
        hidden,
        m,
        d,
        eps,
        tail_eps,
        output_scale,
        None,
        bounds,
    )
}

/// Dense blocks and the shared branch of a sparse layer have the same
/// projection, activation rounding and optional scale semantics.
pub(crate) enum DenseWeights {
    Layer,
    Shared,
}

pub(crate) fn dense_product(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    scope: WeightScope,
    kind: DenseWeights,
    b: &DenseBinding,
    norm: Option<Port>,
    hidden: Port,
    m: u64,
    d: u64,
    eps: f32,
    [gate_bound, up_bound]: [Option<Port>; 2],
) -> Result<(Port, Port), String> {
    let role = |kind| WeightRole { scope, kind };
    let (gate_kind, up_kind) = match kind {
        DenseWeights::Layer => (WeightKind::DenseGate, WeightKind::DenseUp),
        DenseWeights::Shared => (WeightKind::SharedGate, WeightKind::SharedUp),
    };
    let up = weights.weight(g, role(up_kind));
    let up_scale = (b.scales.up > 0).then(|| weights.scale(g, role(up_kind)));
    let out_rows = identity(g, m);
    let product = g.local(b.activation, &[m, b.features]);
    let mut args = vec![
        ("M", Dim(m)),
        ("O", Dim(m)),
        ("H", Dim(d)),
        ("F", Dim(b.features)),
        ("residual", Read(hidden)),
        ("norm", read(norm)),
        ("up_weight", Read(up)),
        ("out_rows", Read(out_rows)),
        ("up_scale", read(up_scale)),
        ("eps", F32(eps)),
        ("out", Write(product)),
    ];
    if b.gate.is_some() {
        let gate = weights.weight(g, role(gate_kind));
        let scale = (b.scales.gate > 0).then(|| weights.scale(g, role(gate_kind)));
        args.extend([
            ("gate_weight", Read(gate)),
            ("gate_scale", read(scale)),
            ("gate_bound", read(gate_bound)),
            ("up_bound", read(up_bound)),
        ]);
        let mut spec = ops::dense_expand_spec(b, norm.is_some(), g.precision());
        spec.has_gate_bound = gate_bound.is_some();
        spec.has_up_bound = up_bound.is_some();
        g.call::<entries::dense_expand::Entry>(&spec, &args)?;
    } else {
        g.call::<entries::dense_up::Entry>(
            &ops::dense_up_spec(b, norm.is_some(), g.precision()),
            &args,
        )?;
    }
    Ok((product, out_rows))
}

pub(crate) fn dense_output(
    g: &mut DraftGraph,
    hidden: Port,
    product: Port,
    out_rows: Port,
    down: Port,
    down_scale: Option<Port>,
    down_bound: Option<Port>,
    m: u64,
    d: u64,
    f: u64,
    activation: Element,
    weight: Element,
    streams: Option<StreamResidual>,
) -> Result<Port, String> {
    if let Some(carry) = streams.filter(|s| s.comb.is_some()) {
        // Sinkhorn carries a full mixing matrix, separately from injection.
        let projected = project_bound(
            g,
            product,
            down,
            down_scale,
            down_bound,
            m,
            1,
            f,
            d,
            activation,
            weight,
            Element::f32(),
        )?;
        return stream_join(g, carry, projected, m, d);
    }
    let (count, residual, inject) = match streams {
        Some(s) => (s.count, s.streams, Some(s.inject)),
        None => (1, g.reshape(hidden, &[m, 1, d]), None),
    };
    let out = g.local(Element::f32(), &[m, count, d]);
    let spec = entries::dense_output::Spec {
        a: activation,
        dw: weight,
        has_inject: inject.is_some(),
        has_down_scale: down_scale.is_some(),
        has_down_bound: down_bound.is_some(),
        precision: g.precision(),
    };
    g.call::<entries::dense_output::Entry>(
        &spec,
        &[
            ("M", Dim(m)),
            ("O", Dim(m)),
            ("H", Dim(d)),
            ("SN", Dim(count)),
            ("F", Dim(f)),
            ("IN", Dim(inject.map_or(0, |_| count))),
            ("residual", Read(residual)),
            ("inject", read(inject)),
            ("product", Read(product)),
            ("down_weight", Read(down)),
            ("out_rows", Read(out_rows)),
            ("down_scale", read(down_scale)),
            ("down_bound", read(down_bound)),
            ("out", Write(out)),
        ],
    )?;
    Ok(if streams.is_some() {
        out
    } else {
        g.reshape(out, &[m, d])
    })
}

pub(crate) fn dense_layer(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    scope: WeightScope,
    b: &DenseBinding,
    hidden: Port,
    m: u64,
    d: u64,
    eps: f32,
    tail_eps: f32,
    output_scale: Option<Port>,
    streams: Option<StreamResidual>,
    [gate_bound, up_bound, down_bound]: [Option<Port>; 3],
) -> Result<Port, String> {
    let role = |kind| WeightRole { scope, kind };
    let norm = streams
        .is_none()
        .then(|| weights.weight(g, role(WeightKind::InputNorm)));
    let (product, out_rows) = dense_product(
        g,
        weights,
        scope,
        DenseWeights::Layer,
        b,
        norm,
        hidden,
        m,
        d,
        eps,
        [gate_bound, up_bound],
    )?;
    let down = weights.weight(g, role(WeightKind::DenseDown));
    let down_scale = (b.scales.down > 0).then(|| weights.scale(g, role(WeightKind::DenseDown)));
    if b.tail != SublayerTail::Residual {
        let projected = project_bound(
            g,
            product,
            down,
            down_scale,
            down_bound,
            m,
            1,
            b.features,
            d,
            b.activation,
            b.down,
            Element::f32(),
        )?;
        return residual_tail(
            g,
            weights,
            scope,
            b.tail,
            hidden,
            projected,
            m,
            d,
            tail_eps,
            output_scale,
        );
    }
    dense_output(
        g,
        hidden,
        product,
        out_rows,
        down,
        down_scale,
        down_bound,
        m,
        d,
        b.features,
        b.activation,
        b.down,
        streams,
    )
}

/// One optional column group of the attention projection.
type Segment = Option<(WeightKind, Element, u64)>;

fn metadata(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    load: &crate::ModelLoadPlan,
    role: WeightRole,
) -> (Option<Port>, Option<Port>) {
    let plan = load.weight_by_role(role);
    let scale = plan
        .is_some_and(|p| p.scale.is_some())
        .then(|| weights.scale(g, role));
    let bound = plan
        .is_some_and(|p| p.bound > 0)
        .then(|| weights.bound(g, role));
    (scale, bound)
}

fn projection(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    scope: WeightScope,
    mut spec: entries::attention_project::Spec,
    input: Port,
    norm: Option<Port>,
    m: u64,
    d: u64,
    eps: f32,
    segments: [Segment; 6],
    load: &crate::ModelLoadPlan,
) -> Result<[Option<Port>; 6], String> {
    let mut outputs = [None; 6];
    let mut args = vec![
        ("M", Dim(m)),
        ("D", Dim(d)),
        ("hidden", Read(input)),
        ("input_norm", read(norm)),
        ("eps", F32(eps)),
    ];
    for (segment, (scale_name, bound_name, has_scale, has_bound)) in segments.iter().zip([
        (
            "query_scale",
            "query_bound",
            &mut spec.has_query_scale,
            &mut spec.has_query_bound,
        ),
        (
            "gate_scale",
            "gate_bound",
            &mut spec.has_gate_scale,
            &mut spec.has_gate_bound,
        ),
        (
            "key_scale",
            "key_bound",
            &mut spec.has_key_scale,
            &mut spec.has_key_bound,
        ),
        (
            "value_scale",
            "value_bound",
            &mut spec.has_value_scale,
            &mut spec.has_value_bound,
        ),
    ]) {
        let (scale, bound) = segment
            .map(|(kind, _, _)| metadata(g, weights, load, WeightRole { scope, kind }))
            .unwrap_or_default();
        *has_scale = scale.is_some();
        *has_bound = bound.is_some();
        args.extend([(scale_name, read(scale)), (bound_name, read(bound))]);
    }
    spec.has_input_norm = norm.is_some();
    for (i, (dim, name, out, weight, has_weight, has_out)) in [
        (
            "Q",
            "query_weight",
            "query_out",
            &mut spec.qw,
            &mut spec.has_query_weight,
            &mut spec.has_query_out,
        ),
        (
            "GR",
            "gate_weight",
            "gate_out",
            &mut spec.gw,
            &mut spec.has_gate_weight,
            &mut spec.has_gate_out,
        ),
        (
            "K",
            "key_weight",
            "key_out",
            &mut spec.kw,
            &mut spec.has_key_weight,
            &mut spec.has_key_out,
        ),
        (
            "V",
            "value_weight",
            "value_out",
            &mut spec.vw,
            &mut spec.has_value_weight,
            &mut spec.has_value_out,
        ),
        (
            "IQ",
            "indexer_query_weight",
            "indexer_query_out",
            &mut spec.iqw,
            &mut spec.has_indexer_query_weight,
            &mut spec.has_indexer_query_out,
        ),
        (
            "IK",
            "indexer_key_weight",
            "indexer_key_out",
            &mut spec.ikw,
            &mut spec.has_indexer_key_weight,
            &mut spec.has_indexer_key_out,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        *has_weight = segments[i].is_some();
        *has_out = *has_weight;
        if let Some((kind, element, n)) = segments[i] {
            *weight = element;
            let w = weights.weight(g, WeightRole { scope, kind });
            let dst = g.local(if i == 5 { spec.iy } else { spec.y }, &[m, n]);
            args.extend([(dim, Dim(n)), (name, Read(w)), (out, Write(dst))]);
            outputs[i] = Some(dst);
        } else {
            args.extend([(dim, Dim(0)), (name, Absent), (out, Absent)]);
        }
    }
    g.call::<entries::attention_project::Entry>(&spec, &args)?;
    Ok(outputs)
}

pub(crate) fn attention(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    scope: WeightScope,
    b: &AttentionBinding,
    hidden: Port,
    c: AttentionControls,
    history: History,
    rotary: Rotary,
    eps: f32,
    head_eps: f32,
    scale: f32,
    tail_eps: f32,
    output_scale: Option<Port>,
    load: &crate::ModelLoadPlan,
) -> Result<Option<Port>, String> {
    let norm = weights.weight(
        g,
        WeightRole {
            scope,
            kind: WeightKind::InputNorm,
        },
    );
    attention_with_input(
        g,
        weights,
        scope,
        b,
        hidden,
        c,
        history,
        rotary,
        eps,
        head_eps,
        scale,
        tail_eps,
        output_scale,
        Some(norm),
        load,
    )
}

pub(crate) fn attention_with_input(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    scope: WeightScope,
    b: &AttentionBinding,
    hidden: Port,
    c: AttentionControls,
    history: History,
    rotary: Rotary,
    eps: f32,
    head_eps: f32,
    scale: f32,
    tail_eps: f32,
    output_scale: Option<Port>,
    norm: Option<Port>,
    load: &crate::ModelLoadPlan,
) -> Result<Option<Port>, String> {
    attention_layer(
        g,
        weights,
        scope,
        b,
        hidden,
        c,
        history,
        rotary,
        eps,
        head_eps,
        scale,
        tail_eps,
        output_scale,
        norm,
        None,
        eps,
        None,
        load,
    )
}

pub(crate) fn attention_layer(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    scope: WeightScope,
    b: &AttentionBinding,
    hidden: Port,
    c: AttentionControls,
    history: History,
    rotary: Rotary,
    eps: f32,
    head_eps: f32,
    scale: f32,
    tail_eps: f32,
    output_scale: Option<Port>,
    norm: Option<Port>,
    streams: Option<StreamResidual>,
    rank_eps: f32,
    indexer: Option<&Indexer>,
    load: &crate::ModelLoadPlan,
) -> Result<Option<Port>, String> {
    use entries::attention_project::ProjectMode;
    let m = c.m;
    let append = c.visible.is_none();
    let b = &AttentionBinding {
        key_value_only: append,
        ..*b
    };
    let a = b.shape.widths;
    let mode = if append {
        ProjectMode::DraftHistoryOnly
    } else {
        ProjectMode::Full
    };
    let mut spec = ops::attention_project_spec(b, mode, norm.is_some(), g.precision());
    let query_kind = if b.shape.interleaved_gate() > 0 {
        WeightKind::QueryGate
    } else {
        WeightKind::Query
    };
    let mut segments = [
        (!append).then(|| {
            (
                if b.low_rank_query.is_some() {
                    WeightKind::QueryDown
                } else {
                    query_kind
                },
                b.query_segment(),
                b.query_segment_rows(),
            )
        }),
        b.gate()
            .filter(|_| !append)
            .map(|e| (WeightKind::AttentionGate, e, b.shape.gate_rows())),
        b.key().map(|e| (WeightKind::Key, e, b.shape.key_rows())),
        b.value()
            .map(|e| (WeightKind::Value, e, b.shape.value_rows())),
        None,
        None,
    ];
    let sel = b.selection.zip(indexer);
    let mut iq = None;
    let mut ik = None;
    if let Some((s, idx)) = sel {
        spec.iy = Element::f32();
        ik = Some((WeightKind::IndexerKey, s.keys.projection, s.indexer.width));
        if idx.scored.is_some() {
            iq = Some((
                WeightKind::IndexerQuery,
                s.indexer.query,
                s.indexer.heads * s.indexer.width,
            ));
        }
        if b.fuses_selection_projections() {
            segments[4] = iq;
            segments[5] = ik;
        }
    }
    let [mut q, gate, k, v, mut iq_out, mut ik_out] = projection(
        g, weights, scope, spec, hidden, norm, m, a.hidden, eps, segments, load,
    )?;
    if let Some((s, _)) = sel.filter(|_| !b.fuses_selection_projections()) {
        let mut spec = ops::attention_selection_project_spec(b, norm.is_some(), g.precision())
            .expect("the selected read is not part of the main projection");
        spec.iy = Element::f32();
        let from_hidden = s.indexer.input == magnitude_family_contracts::IndexerInput::Hidden;
        let out = projection(
            g,
            weights,
            scope,
            spec,
            hidden,
            norm,
            m,
            a.hidden,
            eps,
            [
                None,
                None,
                None,
                None,
                if from_hidden { iq } else { None },
                ik,
            ],
            load,
        )?;
        iq_out = out[4];
        ik_out = out[5];
    }
    if let (Some(rank), Some(down)) = (b.low_rank_query, q) {
        let wide = g.local(Element::f32(), &[m, rank.rank]);
        g.call::<entries::widen_rows::Entry>(
            &entries::widen_rows::Spec {
                a: b.activation,
                precision: g.precision(),
            },
            &[
                ("M", Dim(m)),
                ("D", Dim(rank.rank)),
                ("rows", Read(down)),
                ("widened", Write(wide)),
            ],
        )?;
        let qr_norm = weights.weight(
            g,
            WeightRole {
                scope,
                kind: WeightKind::QueryDownNorm,
            },
        );
        let spec = ops::attention_low_rank_query_up_spec(b, g.precision()).expect("low-rank query");
        let out = projection(
            g,
            weights,
            scope,
            spec,
            wide,
            Some(qr_norm),
            m,
            rank.rank,
            rank_eps,
            [
                Some((query_kind, b.query, b.query_rows())),
                None,
                None,
                None,
                iq.filter(|_| iq_out.is_none()),
                None,
            ],
            load,
        )?;
        q = out[0];
        iq_out = iq_out.or(out[4]);
    }
    if let (Some(qp), Some(absorbed)) = (q, b.absorbed()) {
        let s = absorbed.shape;
        let w = weights.weight(
            g,
            WeightRole {
                scope,
                kind: WeightKind::QueryKeys,
            },
        );
        let (scale, bound) = metadata(
            g,
            weights,
            load,
            WeightRole {
                scope,
                kind: WeightKind::QueryKeys,
            },
        );
        q = Some(project_bound(
            g,
            qp,
            w,
            scale,
            bound,
            m,
            s.heads,
            s.width,
            s.keys,
            b.activation,
            absorbed.element,
            b.activation,
        )?);
    }
    let selection = match sel {
        Some((s, idx)) => idx.record(
            g,
            weights,
            scope,
            b,
            &s,
            hidden,
            norm,
            eps,
            c,
            rotary,
            iq_out,
            ik_out.ok_or("indexer needs key projection")?,
            load,
        )?,
        None => c.selection,
    };
    let mut weight = |kind| weights.weight(g, WeightRole { scope, kind });
    let form = &b.shape.form;
    let query = (form.query_norm && !append).then(|| weight(WeightKind::QueryNorm));
    let key = (form.key_norm && k.is_some()).then(|| weight(WeightKind::KeyNorm));
    let sinks = (form.sinks && !append).then(|| weight(WeightKind::AttentionSinks));
    let sinks = sinks.map(|p| g.view(p, Element::f32(), &[a.kv_heads, a.group], 0));
    let value = form.value_norm.then(|| {
        g.constant(
            Element::f32(),
            &[a.width],
            (0..a.width).flat_map(|_| 1.0_f32.to_le_bytes()).collect(),
        )
    });
    let norms = HeadNorms {
        query,
        key,
        value,
        sinks,
    };
    let rows = AttentionRows {
        m,
        segments: c.segments,
        q: q.map(|q| {
            g.reshape(
                q,
                &[m, a.kv_heads, a.group, a.width + b.shape.interleaved_gate()],
            )
        }),
        gate: gate.map(|p| g.reshape(p, &[m, a.kv_heads, a.group, b.shape.separate_gate()])),
        k: k.map(|p| g.reshape(p, &[m, a.kv_heads, a.width])),
        v: v.or_else(|| {
            (form.is_fresh() && !form.stored_key())
                .then_some(k)
                .flatten()
        })
        .map(|p| g.reshape(p, &[m, a.kv_heads, a.width])),
        coordinates: c.coordinates,
        visible: c.visible,
        fresh: c.fresh,
        destinations: c.destinations,
        selection,
    };
    let Some(attended) = attend_rows(
        g,
        b,
        rows,
        history,
        rotary,
        norms,
        head_eps,
        scale,
        c.softplus_gate,
    )?
    else {
        return Ok(None);
    };
    let (input, groups, width) = if let Some(grouped) = b.grouped {
        let s = grouped.shape;
        let w = weights.weight(
            g,
            WeightRole {
                scope,
                kind: WeightKind::AttentionOutputGrouped,
            },
        );
        let (scale, bound) = metadata(
            g,
            weights,
            load,
            WeightRole {
                scope,
                kind: WeightKind::AttentionOutputGrouped,
            },
        );
        (
            project_bound(
                g,
                attended,
                w,
                scale,
                bound,
                m,
                s.groups,
                s.inputs,
                s.rank,
                b.activation,
                grouped.element,
                b.activation,
            )?,
            s.groups,
            s.rank,
        )
    } else {
        (attended, a.kv_heads * a.group, a.width)
    };
    let output = weights.weight(
        g,
        WeightRole {
            scope,
            kind: WeightKind::AttentionOutput,
        },
    );
    let (scale, bound) = metadata(
        g,
        weights,
        load,
        WeightRole {
            scope,
            kind: WeightKind::AttentionOutput,
        },
    );
    let d = a.hidden;
    let out = if streams.is_some() || b.tail != SublayerTail::Residual {
        let projected = project_bound(
            g,
            input,
            output,
            scale,
            bound,
            m,
            1,
            groups * width,
            d,
            b.activation,
            b.output,
            Element::f32(),
        )?;
        if let Some(streams) = streams {
            stream_join(g, streams, projected, m, d)?
        } else {
            residual_tail(
                g,
                weights,
                scope,
                b.tail,
                hidden,
                projected,
                m,
                d,
                tail_eps,
                output_scale,
            )?
        }
    } else {
        let gated = g.reshape(input, &[m, groups, width]);
        let out = g.local(Element::f32(), &[m, d]);
        let mut spec =
            ops::attention_output_spec_from_binding(b, false, scale.is_some(), g.precision());
        spec.has_output_bound = bound.is_some();
        g.call::<entries::attention_output::Entry>(
            &spec,
            &[
                ("M", Dim(m)),
                ("D", Dim(d)),
                ("Q", Dim(groups)),
                ("W", Dim(width)),
                ("hidden", Read(hidden)),
                ("gated", Read(gated)),
                ("output_weight", Read(output)),
                ("output_scale", read(scale)),
                ("output_bound", read(bound)),
                ("out", Write(out)),
            ],
        )?;
        out
    };
    Ok(Some(out))
}

pub(crate) fn stream_join(
    g: &mut DraftGraph,
    streams: StreamResidual,
    projected: Port,
    m: u64,
    d: u64,
) -> Result<Port, String> {
    let out = g.local(Element::f32(), &[m, streams.count, d]);
    use entries::stream_join::StreamJoinMode;
    let mode = if streams.comb.is_some() {
        StreamJoinMode::Sinkhorn
    } else {
        StreamJoinMode::Diagonal
    };
    g.call::<entries::stream_join::Entry>(
        &ops::stream_join_spec(mode, true, streams.comb.is_some(), g.precision()),
        &[
            ("M", Dim(m)),
            ("H", Dim(d)),
            ("SN", Dim(streams.count)),
            ("residual", Read(streams.streams)),
            ("y", Read(projected)),
            ("post", Read(streams.inject)),
            ("comb", read(streams.comb)),
            ("result", Write(out)),
        ],
    )?;
    Ok(out)
}

/// The selected-read store is updated on *every* pass, including causal
/// priming. Only the scored classes consume the pooled keys immediately.
pub(crate) struct Indexer {
    pub window: Port,
    pub window_coordinates: Port,
    pub keys: Port,
    pub window_visible: Port,
    pub window_destinations: Port,
    pub block_destinations: Port,
    pub window_rows: u64,
    pub block_rows: u64,
    pub win_slab: u32,
    pub blk_slab: u32,
    pub key_eps: f32,
    pub scored: Option<Scored>,
}

pub(crate) struct Scored {
    pub visible: Port,
    pub complete: Port,
    pub units: Port,
    pub scale: f32,
    pub eps: f32,
}

impl Indexer {
    fn record(
        &self,
        g: &mut DraftGraph,
        weights: &mut WeightPorts,
        scope: WeightScope,
        b: &AttentionBinding,
        s: &crate::SelectionBinding,
        hidden: Port,
        norm: Option<Port>,
        eps: f32,
        c: AttentionControls,
        rotary: Rotary,
        query: Option<Port>,
        key: Port,
        load: &crate::ModelLoadPlan,
    ) -> Result<Option<Port>, String> {
        let m = c.m;
        let w = s.indexer.width;
        let pairs = b.shape.widths.rotary_pairs;
        let unrotated = w
            .checked_sub(2 * pairs)
            .ok_or("indexer rotary width exceeds its query width")?;
        let head = s
            .indexer
            .head_weights
            .filter(|_| self.scored.is_some())
            .map(|e| (WeightKind::IndexerHeadWeights, e, s.indexer.heads));
        let gate = s.keys.gate.map(|e| (WeightKind::IndexerKeyGate, e, w));
        let (head_weights, gate) = if gate.is_some() || head.is_some() {
            let spec = ops::attention_selection_auxiliary_spec(b, norm.is_some(), g.precision())
                .expect("selected reads with auxiliary weights have a projection");
            let out = projection(
                g,
                weights,
                scope,
                spec,
                hidden,
                norm,
                m,
                b.shape.widths.hidden,
                eps,
                [None, None, None, None, head, gate],
                load,
            )?;
            (out[4], out[5])
        } else {
            (None, None)
        };
        let role = |kind| WeightRole { scope, kind };
        let position = s
            .keys
            .place
            .then(|| weights.weight(g, role(WeightKind::IndexerKeyGatePosition)));
        let key_norm = weights.weight(g, role(WeightKind::IndexerKeyNorm));
        let bias = s
            .keys
            .token_norm
            .then(|| weights.weight(g, role(WeightKind::IndexerKeyNormBias)));
        let latent = g.local(Element::f32(), &[m, w]);
        let rows = g.local(Element::i32(), &[m]);
        let coords = g.local(Element::i32(), &[m, 4]);
        let window = g.view(
            self.window,
            Element::f32(),
            &[self.window_rows, 1 + s.keys.gt(), w],
            0,
        );
        let keys = g.view(self.keys, Element::f32(), &[self.block_rows, w], 0);
        let key_rounding = s.indexer.key_rounding;
        g.call::<entries::pool_rows::Entry>(
            &ops::pool_rows_spec_from_selection(b, s, g.precision()),
            &[
                ("M", Dim(m)),
                ("TW", Dim(self.window_rows)),
                ("TB", Dim(self.block_rows)),
                ("W", Dim(w)),
                ("R", Dim(c.segments)),
                ("C", Dim(1 + s.keys.gt())),
                ("P", Dim(pairs)),
                ("u", Read(key)),
                ("g", read(gate)),
                ("position", read(position)),
                ("norm", Read(key_norm)),
                ("bias", read(bias)),
                ("rotary_components", Read(rotary.components)),
                ("rotary_frequencies", Read(rotary.frequencies)),
                ("rotary_amplitudes", Read(rotary.amplitudes)),
                ("coordinates", Read(c.coordinates)),
                ("window_visible", Read(self.window_visible)),
                ("window_destinations", Read(self.window_destinations)),
                ("block_destinations", Read(self.block_destinations)),
                ("window_rows", Update(window)),
                ("window_coordinates", Update(self.window_coordinates)),
                ("block_rows", Update(keys)),
                ("win_slab", U32(self.win_slab)),
                ("blk_slab", U32(self.blk_slab)),
                ("eps", F32(self.key_eps)),
                ("block", I32(key_rounding.block)),
                ("element", I32(key_rounding.element)),
                ("rounding_scale", I32(key_rounding.scale)),
                ("amax_floor", F32(key_rounding.amax_floor())),
                ("latent", Write(latent)),
                ("latent_rows", Write(rows)),
                ("latent_coordinates", Write(coords)),
            ],
        )?;
        let Some(score) = &self.scored else {
            return Ok(None);
        };
        let heads = s.indexer.heads;
        let query = g.reshape(
            query.ok_or("scoring needs an indexer query")?,
            &[m, heads, w],
        );
        let norm = (s.indexer.query_norm > 0)
            .then(|| weights.weight(g, role(WeightKind::IndexerQueryNorm)));
        let rounding = s.indexer.query_rounding;
        let scores = g.local(Element::f32(), &[m, s.shape.units()]);
        g.call::<entries::indexer_score::Entry>(
            &ops::indexer_score_spec_from_selection(b, s, g.precision()),
            &[
                ("M", Dim(m)),
                ("H", Dim(heads)),
                ("P", Dim(pairs)),
                ("TB", Dim(self.block_rows)),
                ("R", Dim(c.segments)),
                ("N", Dim(s.shape.units())),
                ("S", Dim(unrotated)),
                ("query", Read(query)),
                ("query_norm", read(norm)),
                ("head_weights", read(head_weights)),
                ("rotary_components", Read(rotary.components)),
                ("rotary_frequencies", Read(rotary.frequencies)),
                ("rotary_amplitudes", Read(rotary.amplitudes)),
                ("coordinates", Read(c.coordinates)),
                ("keys", Read(keys)),
                ("spans", Read(score.visible)),
                ("scale", F32(score.scale)),
                ("eps", F32(score.eps)),
                ("block", I32(rounding.block)),
                ("element", I32(rounding.element)),
                ("rounding_scale", I32(rounding.scale)),
                ("amax_floor", F32(rounding.amax_floor())),
                ("slab_rows", U32(self.blk_slab)),
                ("scores", Write(scores)),
            ],
        )?;
        let picks = g.local(Element::i32(), &[m, s.indexer.top]);
        g.call::<entries::rows_topk::Entry>(
            &ops::rows_topk_spec_from_selection(s, g.precision()),
            &[
                ("M", Dim(m)),
                ("N", Dim(s.shape.units())),
                ("R", Dim(1)),
                ("TB", Dim(self.block_rows + 1)),
                ("scores", Read(scores)),
                ("complete", Read(score.complete)),
                ("spans", Read(score.units)),
                ("selected", Write(picks)),
            ],
        )?;
        let bitmap = g.local(Element::u32(), &[m, s.shape.words]);
        let units = g.local(Element::i32(), &[m, s.indexer.top + 1]);
        g.call::<entries::unit_reads::Entry>(
            &ops::unit_reads_spec(true, g.precision()),
            &[
                ("M", Dim(m)),
                ("K", Dim(s.indexer.top)),
                ("B", Dim(s.shape.words)),
                ("U", Dim(self.block_rows + 1)),
                ("picks", Read(picks)),
                ("complete", Read(score.complete)),
                ("bitmap", Write(bitmap)),
                ("units", Write(units)),
            ],
        )?;
        Ok(Some(bitmap))
    }
}
