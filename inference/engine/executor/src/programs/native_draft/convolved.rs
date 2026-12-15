//! DFlash2 runs both mixer and MLP over a causal convolution. A sublayer's
//! two halves share their coefficient projection. Only the first sublayer
//! needs a standalone RMSNorm. Every subsequent norm is computed as the
//! preceding residual is written, including across layer boundaries.

use super::{draft_sublayer, DraftGeometry};
use crate::programs::graph::{
    attention::{
        attend, identity, project_bound, AttentionControls, AttentionRows, HeadNorms, History, Rotary,
    },
    draft::{Arg, Arg::*, DraftGraph, Port},
    readout::features,
    weights::WeightPorts,
};
use crate::{operators::compiled, DraftProgramPlan, FeedForwardProgramSlot, ModelLoadPlan};
use magnitude_family_contracts::{WeightKind, WeightRole, WeightScope};
use magnitude_kernels::entries;
use seismic::Element;

struct Matrix {
    weight: Port,
    element: Element,
    scale: Option<Port>,
    bound: Option<Port>,
}

fn read(p: Option<Port>) -> Arg {
    p.map_or(Absent, Read)
}

struct Rows {
    m: u64,
    d: u64,
    groups: u64,
    kernel: u64,
    block: u32,
    a: Element,
    eps: f32,
}

struct Convolved {
    input: Port,
    dynamic: Port,
    base: Port,
}

impl Rows {
    fn shape(&self) -> [u64; 3] {
        [self.m, self.groups, self.d / self.groups]
    }

    fn begin(
        &self,
        g: &mut DraftGraph,
        weights: &mut WeightPorts,
        scope: WeightScope,
        coefficients: Matrix,
        normed: Port,
        y: Element,
    ) -> Result<Convolved, String> {
        let [m, groups, width] = self.shape();
        let k = self.kernel;
        let dynamic = project_bound(
            g,
            normed,
            coefficients.weight,
            coefficients.scale,
            coefficients.bound,
            m,
            1,
            self.d,
            2 * k * groups,
            self.a,
            coefficients.element,
            Element::f32(),
        )?;
        let dynamic = g.reshape(dynamic, &[m, 2, k, groups]);
        let base = weights.weight(
            g,
            WeightRole {
                scope,
                kind: WeightKind::ConvolutionBase,
            },
        );
        let base = g.view(base, Element::f32(), &[2, k, groups, width], 0);
        let input = g.reshape(normed, &self.shape());
        let out = g.local(y, &self.shape());
        g.call::<entries::draft_convolve_input::Entry>(
            &entries::draft_convolve_input::Spec {
                a: self.a,
                y,
                precision: g.precision(),
            },
            &[
                ("input", Read(input)),
                ("dynamic", Read(dynamic)),
                ("base", Read(base)),
                ("block", U32(self.block)),
                ("out", Write(out)),
            ],
        )?;
        Ok(Convolved {
            input: g.reshape(out, &[m, self.d]),
            dynamic,
            base,
        })
    }

    fn finish(
        &self,
        g: &mut DraftGraph,
        conv: Convolved,
        residual: Port,
        output: Port,
        next_norm: Option<(Port, Element)>,
    ) -> Result<(Port, Option<Port>), String> {
        let [m, groups, width] = self.shape();
        let residual = g.reshape(residual, &self.shape());
        let output = g.reshape(output, &self.shape());
        let next = g.local(Element::f32(), &self.shape());
        let mut args = vec![
            ("residual", Read(residual)),
            ("output", Read(output)),
            ("dynamic", Read(conv.dynamic)),
            ("base", Read(conv.base)),
            ("block", U32(self.block)),
        ];
        let normed = if let Some((weight, nw)) = next_norm {
            let norm = g.view(weight, nw, &[groups, width], 0);
            let normed = g.local(self.a, &self.shape());
            args.extend([
                ("norm", Read(norm)),
                ("eps", F32(self.eps)),
                ("next", Write(next)),
                ("normed", Write(normed)),
            ]);
            g.call::<entries::draft_convolve_residual_norm::Entry>(
                &entries::draft_convolve_residual_norm::Spec {
                    a: self.a,
                    nw,
                    precision: g.precision(),
                },
                &args,
            )?;
            Some(g.reshape(normed, &[m, self.d]))
        } else {
            args.push(("out", Write(next)));
            g.call::<entries::draft_convolve_residual::Entry>(
                &entries::draft_convolve_residual::Spec {
                    precision: g.precision(),
                },
                &args,
            )?;
            None
        };
        Ok((g.reshape(next, &[m, self.d]), normed))
    }

    /// Independent weight representations let all three projections use the
    /// same activation read and preserve each matrix's scale and packing bound.
    fn qkv(
        &self,
        g: &mut DraftGraph,
        input: Port,
        [q, k, v]: [Matrix; 3],
        query_width: u64,
        kv_width: u64,
    ) -> Result<[Port; 3], String> {
        let outputs = [query_width, kv_width, kv_width].map(|n| g.local(self.a, &[self.m, n]));
        let spec = entries::project_segments::Spec {
            a: self.a,
            w0: q.element,
            w1: k.element,
            w2: v.element,
            w3: q.element,
            y: self.a,
            has_w2: true,
            has_w3: false,
            has_y2: true,
            has_y3: false,
            has_w0_scale: q.scale.is_some(),
            has_w1_scale: k.scale.is_some(),
            has_w2_scale: v.scale.is_some(),
            has_w3_scale: false,
            has_w0_bound: q.bound.is_some(),
            has_w1_bound: k.bound.is_some(),
            has_w2_bound: v.bound.is_some(),
            has_w3_bound: false,
            precision: g.precision(),
        };
        g.call::<entries::project_segments::Entry>(
            &spec,
            &[
                ("N3", Dim(0)),
                ("source", Read(input)),
                ("w0", Read(q.weight)),
                ("w1", Read(k.weight)),
                ("w2", Read(v.weight)),
                ("w3", Absent),
                ("w0_scale", read(q.scale)),
                ("w1_scale", read(k.scale)),
                ("w2_scale", read(v.scale)),
                ("w3_scale", Absent),
                ("w0_bound", read(q.bound)),
                ("w1_bound", read(k.bound)),
                ("w2_bound", read(v.bound)),
                ("w3_bound", Absent),
                ("y0", Write(outputs[0])),
                ("y1", Write(outputs[1])),
                ("y2", Write(outputs[2])),
                ("y3", Absent),
            ],
        )?;
        Ok(outputs)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn layer(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry,
    index: usize,
    hidden: Port,
    controls: AttentionControls,
    history: History,
    rotary: Rotary,
    scale: f32,
    rows_per_slot: u64,
    pre_normed: &mut Option<Port>,
) -> Result<Port, String> {
    let binding = plan.convolutions().ok_or("missing draft convolution binding")?;
    let layer = &binding.layers[index];
    let block = &plan.blocks()[index];
    let b = &block.attention;
    let FeedForwardProgramSlot::Dense(dense) = &block.feed_forward else {
        return Err("DFlash2 convolution requires a gated dense feed-forward".into());
    };
    if b.key().is_none() || b.value().is_none() || b.low_rank_query.is_some() || b.absorbed().is_some() {
        return Err("DFlash2 convolution requires full query, key and value projections".into());
    }
    let mixer = draft_sublayer(index, 0)?;
    let ffn = draft_sublayer(index, 1)?;
    let m = controls.m;
    let d = plan.hidden();
    let a = plan.activation();
    let eps = geometry.draft.output_norm.epsilon as f32;
    let rows = Rows {
        m,
        d,
        a,
        eps,
        groups: binding.groups,
        kernel: binding.kernel,
        block: u32::try_from(rows_per_slot).map_err(|_| "draft block exceeds u32")?,
    };
    let matrix = |g: &mut DraftGraph, weights: &mut WeightPorts, scope, kind| -> Result<Matrix, String> {
        let role = WeightRole { scope, kind };
        let w = load
            .weight_by_role(role)
            .ok_or_else(|| format!("missing DFlash2 projection {role:?}"))?;
        Ok(Matrix {
            weight: weights.weight(g, role),
            element: w.resident,
            scale: w.scale.is_some().then(|| weights.scale(g, role)),
            bound: (w.bound > 0).then(|| weights.bound(g, role)),
        })
    };
    let input_norm = |scope| WeightRole {
        scope,
        kind: WeightKind::InputNorm,
    };
    let row_map = identity(g, m);
    let normed = match pre_normed.take() {
        Some(normed) => normed,
        None => {
            let norm = weights.weight(g, input_norm(mixer));
            let input = g.reshape(hidden, &[m, 1, d]);
            features(
                g,
                input,
                Some((norm, layer.attention_norm)),
                row_map,
                m,
                m,
                d,
                1,
                a,
                eps,
            )?
        }
    };
    let coefficients = matrix(g, weights, mixer, WeightKind::ConvolutionProjection)?;
    let conv = rows.begin(g, weights, mixer, coefficients, normed, a)?;
    let dims = b.shape.widths;
    let kv_width = dims.kv_heads * dims.width;
    let q_width = kv_width * dims.group;
    let q = matrix(g, weights, mixer, WeightKind::Query)?;
    let k = matrix(g, weights, mixer, WeightKind::Key)?;
    let v = matrix(g, weights, mixer, WeightKind::Value)?;
    let [q, k, v] = rows.qkv(g, conv.input, [q, k, v], q_width, kv_width)?;
    let inputs = AttentionRows {
        m,
        segments: controls.segments,
        q: Some(g.reshape(q, &[m, dims.kv_heads, dims.group, dims.width])),
        k: Some(g.reshape(k, &[m, dims.kv_heads, dims.width])),
        v: Some(g.reshape(v, &[m, dims.kv_heads, dims.width])),
        gate: None,
        coordinates: controls.coordinates,
        visible: controls.visible,
        fresh: controls.fresh,
        destinations: controls.destinations,
        selection: controls.selection,
    };
    let form = &b.shape.form;
    let mut param = |kind| weights.weight(g, WeightRole { scope: mixer, kind });
    let norms = HeadNorms {
        query: form.query_norm.then(|| param(WeightKind::QueryNorm)),
        key: form.key_norm.then(|| param(WeightKind::KeyNorm)),
        sinks: form.sinks.then(|| param(WeightKind::AttentionSinks)),
        value: form.value_norm.then(|| {
            g.constant(
                Element::f32(),
                &[dims.width],
                (0..dims.width).flat_map(|_| 1.0f32.to_le_bytes()).collect(),
            )
        }),
    };
    let attended = attend(g, b, inputs, history, rotary, norms, eps, scale)?
        .ok_or("DFlash2 attention produced no fresh rows")?;
    let output = matrix(g, weights, mixer, WeightKind::AttentionOutput)?;
    let projected = project_bound(
        g,
        attended,
        output.weight,
        output.scale,
        output.bound,
        m,
        1,
        q_width,
        d,
        a,
        output.element,
        Element::f32(),
    )?;
    let ffn_norm = weights.weight(g, input_norm(ffn));
    let (hidden, normed) = rows.finish(
        g,
        conv,
        hidden,
        projected,
        Some((ffn_norm, layer.feed_forward_norm)),
    )?;

    // dense_expand performs the activation rounding itself, so its input
    // convolution and the final residual contribution stay in f32.
    let coefficients = matrix(g, weights, ffn, WeightKind::ConvolutionProjection)?;
    let conv = rows.begin(
        g,
        weights,
        ffn,
        coefficients,
        normed.expect("requested FFN norm"),
        Element::f32(),
    )?;
    let gate = matrix(g, weights, ffn, WeightKind::DenseGate)?;
    let up = matrix(g, weights, ffn, WeightKind::DenseUp)?;
    let product = g.local(a, &[m, dense.features]);
    let mut spec = compiled::dense_expand_spec(dense, false, g.precision());
    spec.has_gate_bound = gate.bound.is_some();
    spec.has_up_bound = up.bound.is_some();
    g.call::<entries::dense_expand::Entry>(
        &spec,
        &[
            ("residual", Read(conv.input)),
            ("norm", Absent),
            ("gate_weight", Read(gate.weight)),
            ("up_weight", Read(up.weight)),
            ("out_rows", Read(row_map)),
            ("gate_scale", read(gate.scale)),
            ("up_scale", read(up.scale)),
            ("gate_bound", read(gate.bound)),
            ("up_bound", read(up.bound)),
            ("eps", F32(eps)),
            ("out", Write(product)),
        ],
    )?;
    let down = matrix(g, weights, ffn, WeightKind::DenseDown)?;
    let projected = project_bound(
        g,
        product,
        down.weight,
        down.scale,
        down.bound,
        m,
        1,
        dense.features,
        d,
        a,
        down.element,
        Element::f32(),
    )?;
    let next_norm = if let Some(next) = binding.layers.get(index + 1) {
        let scope = draft_sublayer(index + 1, 0)?;
        Some((weights.weight(g, input_norm(scope)), next.attention_norm))
    } else {
        None
    };
    let (result, carry) = rows.finish(g, conv, hidden, projected, next_norm)?;
    *pre_normed = carry;
    Ok(result)
}
