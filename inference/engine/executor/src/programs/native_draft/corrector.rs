//! LiLiCorr correction over the full lattice of mask rows. Each slot has
//! J mask rows and K candidates per row. The ordered walk alone is limited
//! to the requested proposal count. All attention layers see all J*K nodes.

use super::{DraftGeometry, DraftGraphClass, TokenOutput, TokenRows, draft_token_rows};
use crate::programs::graph::{
    attention::{identity, project_bound},
    draft::{Arg::*, DraftGraph, Port},
    readout::features as normalize_rows,
    weights::WeightPorts,
};
use crate::{DraftProgramPlan, ModelLoadPlan};
use magnitude_family_contracts::{
    AffinePart, CorrectorSite as Site, CorrectorWeight as Weight, DraftMethod, WeightKind,
    WeightRole, WeightScope,
};
use magnitude_kernels::entries::{self, corrector_rows::CorrectorRowForm};
use seismic::Element;

fn role(scope: WeightScope, weight: Weight) -> WeightRole {
    WeightRole {
        scope,
        kind: WeightKind::Corrector(weight),
    }
}

fn affine(site: Site, part: AffinePart) -> Weight {
    Weight::Affine { site, part }
}

// Only the additive epilogue accepts a residual. SiLU feeds another
// projection, so it alone rounds the row back to the activation element.
enum Finish {
    Bias,
    Add(Port),
    Silu,
    Unit(f32),
}

struct Builder<'a, 'catalog> {
    g: &'a mut DraftGraph<'catalog>,
    weights: &'a mut WeightPorts,
    load: &'a ModelLoadPlan,
    activation: Element,
}

impl Builder<'_, '_> {
    fn weight(&mut self, scope: WeightScope, weight: Weight) -> Port {
        self.weights.weight(self.g, role(scope, weight))
    }

    fn bias(&mut self, scope: WeightScope, site: Site) -> Port {
        self.weight(scope, affine(site, AffinePart::Bias))
    }

    fn project(
        &mut self,
        scope: WeightScope,
        site: Site,
        source: Port,
        [m, k, n]: [u64; 3],
    ) -> Result<Port, String> {
        let role = role(scope, affine(site, AffinePart::Weight));
        let plan = self
            .load
            .weight_by_role(role)
            .ok_or_else(|| format!("missing LiLiCorr projection {role:?}"))?;
        let matrix = self.weights.weight(self.g, role);
        let scale = plan
            .scale
            .is_some()
            .then(|| self.weights.scale(self.g, role));
        let bound = (plan.bound > 0).then(|| self.weights.bound(self.g, role));
        project_bound(
            self.g,
            source,
            matrix,
            scale,
            bound,
            m,
            1,
            k,
            n,
            self.activation,
            plan.resident,
            Element::f32(),
        )
    }

    fn finished(
        &mut self,
        scope: WeightScope,
        site: Site,
        source: Port,
        shape: [u64; 3],
        finish: Finish,
    ) -> Result<Port, String> {
        use CorrectorRowForm::*;
        let [m, _, n] = shape;
        let values = self.project(scope, site, source, shape)?;
        let bias = self.bias(scope, site);
        let (form, residual, eps, y) = match finish {
            Finish::Bias => (BiasResidual, None, 0., Element::f32()),
            Finish::Add(stream) => (BiasResidual, Some(stream), 0., Element::f32()),
            Finish::Silu => (Silu, None, 0., self.activation),
            Finish::Unit(eps) => (UnitNorm, None, eps, Element::f32()),
        };
        let out = self.g.local(y, &[m, n]);
        let spec = entries::corrector_rows::Spec {
            form,
            y,
            has_residual: residual.is_some(),
            precision: self.g.precision(),
        };
        self.g.call::<entries::corrector_rows::Entry>(
            &spec,
            &[
                ("M", Dim(m)),
                ("N", Dim(n)),
                ("values", Read(values)),
                ("bias", Read(bias)),
                ("residual", residual.map_or(Absent, Read)),
                ("eps", F32(eps)),
                ("out", Write(out)),
            ],
        )?;
        Ok(out)
    }

    fn norm(
        &mut self,
        scope: WeightScope,
        kind: Weight,
        stream: Port,
        [m, d]: [u64; 2],
        element: Element,
        epsilon: f64,
    ) -> Result<Port, String> {
        let norm = self.weight(scope, kind);
        let map = identity(self.g, m);
        let hidden = self.g.reshape(stream, &[m, 1, d]);
        normalize_rows(
            self.g,
            hidden,
            Some((norm, element)),
            map,
            m,
            m,
            d,
            1,
            self.activation,
            epsilon as f32,
        )
    }

    fn token_rows(
        &mut self,
        plan: &DraftProgramPlan,
        geometry: &DraftGeometry,
        ids: Port,
        count: u64,
        width: u64,
        project: bool,
    ) -> Result<(Port, Option<Port>), String> {
        let d = plan.hidden();
        let source = draft_token_rows(
            self.g,
            self.weights,
            self.load,
            plan,
            geometry,
            TokenRows::Candidates(ids),
            count,
            if project {
                TokenOutput::Activation
            } else {
                TokenOutput::Residual(None)
            },
        )?;
        if project {
            let projected =
                self.project(WeightScope::Draft, Site::Token, source, [count, d, width])?;
            Ok((projected, Some(self.bias(WeightScope::Draft, Site::Token))))
        } else {
            Ok((source, None))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn correct(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry,
    class: DraftGraphClass,
    conditioning: Port,
    features: Port,
    logits: Port,
    candidates: Port,
    unary: Port,
    anchor_rows: Port,
    tokens: Port,
) -> Result<(), String> {
    let DraftMethod::LiLiCorr { corrector } = &geometry.draft.method else {
        return Err("candidate correction requires a LiLiCorr draft".into());
    };
    let binding = plan.corrector().ok_or("missing LiLiCorr binding")?;
    if corrector.layers.len() != binding.layers.len() {
        return Err("LiLiCorr layer bindings disagree with the draft".into());
    }
    let (s, j, k, h) = (class.slots, binding.slots, binding.top_k, binding.width);
    let (heads, mlp, factor) = (binding.heads, binding.mlp, binding.factor);
    let d = plan.hidden();
    let a = plan.activation();
    let v = geometry.definition.decoder.active_vocabulary();
    let o = s
        .checked_mul(j)
        .ok_or("LiLiCorr mask row count overflows")?;
    let n = j.checked_mul(k).ok_or("LiLiCorr nodes per slot overflow")?;
    let rows = s
        .checked_mul(n)
        .ok_or("LiLiCorr candidate count overflows")?;
    let three_h = h
        .checked_mul(3)
        .ok_or("LiLiCorr projection width overflows")?;
    let draft = WeightScope::Draft;
    let mut b = Builder {
        g,
        weights,
        load,
        activation: a,
    };

    // Compute log probabilities against the full vocabulary, even when
    // the selected slots represent only a small fraction of it.
    let norm_weight = b.weight(draft, Weight::FeatureNorm(AffinePart::Weight));
    let norm_bias = b.weight(draft, Weight::FeatureNorm(AffinePart::Bias));
    let up_weight = b.weight(draft, affine(Site::FeatureUp, AffinePart::Weight));
    let up_bias = b.bias(draft, Site::FeatureUp);
    let up = b.g.local(a, &[rows, h]);
    b.g.call::<entries::corrector_features::Entry>(
        &entries::corrector_features::Spec {
            a,
            precision: b.g.precision(),
        },
        &[
            ("M", Dim(o)),
            ("V", Dim(v)),
            ("K", Dim(k)),
            ("H", Dim(h)),
            ("logits", Read(logits)),
            ("unary", Read(unary)),
            ("norm_weight", Read(norm_weight)),
            ("norm_bias", Read(norm_bias)),
            ("up_weight", Read(up_weight)),
            ("up_bias", Read(up_bias)),
            ("eps", F32(corrector.feature_norm.epsilon as f32)),
            ("out", Write(up)),
        ],
    )?;
    let feature = b.project(draft, Site::FeatureDown, up, [rows, h, h])?;
    let pass = b.project(draft, Site::Pass, features, [o, d, h])?;
    let (token, token_bias) =
        b.token_rows(plan, geometry, candidates, rows, h, binding.token.is_some())?;

    let shape = [s, j, k, h];
    let feature = b.g.reshape(feature, &shape);
    let pass = b.g.reshape(pass, &[s, j, h]);
    let token = b.g.reshape(token, &shape);
    let pass_bias = b.bias(draft, Site::Pass);
    let feature_bias = b.bias(draft, Site::FeatureDown);
    let slot = b.weight(draft, Weight::SlotEmbedding);
    let rank = b.weight(draft, Weight::RankEmbedding);
    let nodes = b.g.local(Element::f32(), &shape);
    b.g.call::<entries::corrector_nodes::Entry>(
        &entries::corrector_nodes::Spec {
            has_token_bias: token_bias.is_some(),
            precision: b.g.precision(),
        },
        &[
            ("S", Dim(s)),
            ("J", Dim(j)),
            ("K", Dim(k)),
            ("H", Dim(h)),
            ("token", Read(token)),
            ("token_bias", token_bias.map_or(Absent, Read)),
            ("pass", Read(pass)),
            ("pass_bias", Read(pass_bias)),
            ("feature", Read(feature)),
            ("feature_bias", Read(feature_bias)),
            ("slot", Read(slot)),
            ("rank", Read(rank)),
            ("out", Write(nodes)),
        ],
    )?;

    let mut stream = b.g.reshape(nodes, &[rows, h]);
    let attention_bias = b.weight(draft, Weight::AttentionBias);
    let w = h / heads;
    for (index, (layer, bound)) in corrector.layers.iter().zip(&binding.layers).enumerate() {
        let scope = WeightScope::CorrectorLayer(
            u32::try_from(index).map_err(|_| "LiLiCorr layer exceeds u32")?,
        );
        let normed = b.norm(
            scope,
            Weight::AttentionNorm,
            stream,
            [rows, h],
            bound.attention_norm,
            layer.attention_norm.epsilon,
        )?;
        let qkv = b.project(scope, Site::AttentionInput, normed, [rows, h, three_h])?;
        let bias = b.bias(scope, Site::AttentionInput);
        let input_bias = b.g.view(bias, Element::f32(), &[3, heads, w], 0);
        let qkv = b.g.reshape(qkv, &[s, n, 3, heads, w]);
        let attended = b.g.local(a, &[s, n, heads, w]);
        b.g.call::<entries::corrector_attention::Entry>(
            &entries::corrector_attention::Spec {
                a,
                precision: b.g.precision(),
            },
            &[
                ("S", Dim(s)),
                ("N", Dim(n)),
                ("NH", Dim(heads)),
                ("W", Dim(w)),
                ("qkv", Read(qkv)),
                ("input_bias", Read(input_bias)),
                ("bias", Read(attention_bias)),
                ("out", Write(attended)),
            ],
        )?;
        stream = b.finished(
            scope,
            Site::AttentionOutput,
            attended,
            [rows, h, h],
            Finish::Add(stream),
        )?;
        let normed = b.norm(
            scope,
            Weight::MlpNorm,
            stream,
            [rows, h],
            bound.mlp_norm,
            layer.mlp_norm.epsilon,
        )?;
        let activated = b.finished(scope, Site::Up, normed, [rows, h, mlp], Finish::Silu)?;
        stream = b.finished(
            scope,
            Site::Down,
            activated,
            [rows, mlp, h],
            Finish::Add(stream),
        )?;
    }
    let normed = b.norm(
        draft,
        Weight::OutputNorm,
        stream,
        [rows, h],
        binding.output_norm,
        corrector.output_norm.epsilon,
    )?;

    // The final injected row of each slot supplies the separate anchor state.
    let fusion_norm = b.weights.weight(
        b.g,
        WeightRole {
            scope: draft,
            kind: WeightKind::DraftFusionNorm,
        },
    );
    let hidden =
        b.g.view(conditioning, Element::f32(), &[class.entry_rows, 1, d], 0);
    let fused = normalize_rows(
        b.g,
        hidden,
        Some((fusion_norm, plan.fusion_norm())),
        anchor_rows,
        class.entry_rows,
        s,
        d,
        1,
        a,
        geometry.draft.output_norm.epsilon as f32,
    )?;
    let context = b.finished(draft, Site::Context, fused, [s, d, h], Finish::Bias)?;
    let state = b.norm(
        draft,
        Weight::AnchorNorm,
        context,
        [s, h],
        binding.anchor_norm,
        corrector.anchor_norm.epsilon,
    )?;

    let nodes = b.g.reshape(normed, &[s, n, h]);
    let joined = b.g.local(a, &[s, n, 3, h]);
    b.g.call::<entries::corrector_factors::Entry>(
        &entries::corrector_factors::Spec {
            a,
            precision: b.g.precision(),
        },
        &[
            ("S", Dim(s)),
            ("N", Dim(n)),
            ("H", Dim(h)),
            ("nodes", Read(nodes)),
            ("anchor", Read(state)),
            ("out", Write(joined)),
        ],
    )?;
    let factored = b.finished(
        draft,
        Site::FactorInput,
        joined,
        [rows, three_h, h],
        Finish::Silu,
    )?;
    let unit = || Finish::Unit(corrector.vector_epsilon as f32);
    let outgoing = b.finished(draft, Site::Outgoing, factored, [rows, h, factor], unit())?;
    let incoming = b.finished(draft, Site::Incoming, factored, [rows, h, factor], unit())?;
    let anchor = b.finished(draft, Site::Anchor, state, [s, h, factor], unit())?;
    let candidates = b.g.reshape(candidates, &[s, j, k]);
    let incoming = b.g.reshape(incoming, &[s, j, k, factor]);
    let outgoing = b.g.reshape(outgoing, &[s, j, k, factor]);
    let selection = b.g.reshape(tokens, &[class.proposals, s]);
    b.g.call::<entries::corrector_path::Entry>(
        &entries::corrector_path::Spec {
            precision: b.g.precision(),
        },
        &[
            ("S", Dim(s)),
            ("J", Dim(j)),
            ("K", Dim(k)),
            ("F", Dim(factor)),
            ("P", Dim(class.proposals)),
            ("V", Dim(v)),
            ("candidates", Read(candidates)),
            ("incoming", Read(incoming)),
            ("outgoing", Read(outgoing)),
            ("anchor", Read(anchor)),
            ("selection", Write(selection)),
        ],
    )
}
