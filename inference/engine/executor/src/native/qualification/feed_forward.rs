//! Non-degenerate feed-forward witnesses. Resident bank weights decode to `1.0`
//! while tier and record bank weights decode to `2.0`, exercised with mixed
//! positive/negative `sources`/`placement`, multi-column `N >= 4` outputs, and
//! both `RowRegime::Decode` (`M = 1`) and `RowRegime::Prefill` (`M = 32`,
//! inside `RowRegime::Prefill`'s `17..2049` served row range).
//! Direct projection inputs are exact multiples of six scaled by a power of
//! two, so NVFP4 row encoding preserves them. For intermediate rows, apply the
//! weight’s actual operand recipe after activation rounding and any basis
//! rotation.
use super::{CatalogFailure, Checks, QualificationCase, WIDTH, dense_bytes, weights};
use magnitude_kernels::entries::{
    dense_expand, dense_output, dense_up, moe_tail, routed_combine, routed_down,
    routed_down_norm_combine, routed_expand, routed_expert_norm, routed_experts, routed_experts_up,
    routed_gate_up, routed_group, routed_output, routed_route, routed_route_shared, routed_scatter,
    routed_select, routed_up,
};
use seismic::cpu::math::{gelu_tanh as gelu, silu};
use seismic::cpu::quant::nvfp4::apply_recipe;
use seismic::kernel::{CertifiedTensor, F32Bits, RowRegime};
use seismic::{Element, Tensor, float_literal, rht};

const D: usize = WIDTH as usize;
const N_COLS: usize = 4;
const PREFILL_M: usize = 32;
const X: f32 = 6. / 32.;
const DOT: f32 = X * WIDTH as f32;
// With norm weights 1/4, make the RMS denominator exactly 1/4, too.
const EPS: f32 = 1. / 16. - X * X;

pub(super) fn qualify_feed_forward(
    check: &Checks<'_>,
    cases: &mut Vec<QualificationCase>,
) -> Result<(), CatalogFailure> {
    // Different cuts (resident, streamed and grouped) expose different
    // component calls. Only report categories actually dispatched.
    let mark = |case, before, cases: &mut Vec<_>| {
        if check.probes.borrow().len() > before {
            cases.push(case);
        }
    };
    let start = check.probes.borrow().len();
    for (regime, rows) in [
        (RowRegime::Decode, 1usize),
        (RowRegime::Verify, 2usize),
        (RowRegime::Prefill, PREFILL_M),
    ] {
        Checks { regime, ..*check }.dense_branches(rows)?;
    }
    mark(QualificationCase::TargetDense, start, cases);

    let start = check.probes.borrow().len();
    for (regime, rows) in [(RowRegime::Decode, 1usize), (RowRegime::Prefill, PREFILL_M)] {
        Checks { regime, ..*check }.shared_routing(rows)?;
    }
    mark(QualificationCase::TargetRouted, start, cases);

    let start = check.probes.borrow().len();
    for (regime, rows) in [(RowRegime::Decode, 1usize), (RowRegime::Prefill, PREFILL_M)] {
        let scoped = Checks { regime, ..*check };
        scoped.general_routing(rows)?;
        scoped.parallel_tail(rows)?;
    }
    Checks {
        regime: RowRegime::Prefill,
        ..*check
    }
    .grouped_experts()?;
    mark(QualificationCase::TargetGeneralRouted, start, cases);
    Ok(())
}

fn round(a: Element, x: f32) -> f32 {
    float_literal(a.dtype().expect("float activation"), f64::from(x)).to_f64() as f32
}

fn glu(
    g: f32,
    u: f32,
    limit: Option<F32Bits>,
    gate_cap: Option<F32Bits>,
    up_cap: Option<F32Bits>,
    activate: fn(f32) -> f32,
) -> f32 {
    match (limit, gate_cap, up_cap) {
        (None, Some(gate), Some(up)) => {
            let (a, b) = (gate.to_f32(), up.to_f32());
            a * (g / a).tanh() / (1.0 + (-g).exp()) * (b * (u / b).tanh())
        }
        (Some(limit), None, None) => {
            let cap = limit.to_f32();
            activate(g.min(cap)) * u.clamp(-cap, cap)
        }
        (None, None, None) => activate(g) * u,
        _ => unreachable!("invalid staged GLU limits"),
    }
}

impl Checks<'_> {
    /// Exact `2.0` weight tensor used for tier / record banks so resident (`1.0`)
    /// vs tier/record (`2.0`) dispatch is distinguished numerically.
    fn double_weight(&self, element: Element, shape: &[u64]) -> Result<Tensor, CatalogFailure> {
        let bytes = if element.dtype().is_some() {
            dense_bytes(element, &[2.0]).repeat(shape.iter().product::<u64>() as usize)
        } else {
            weights::double_weights(element, shape).ok_or_else(|| {
                self.error(
                    "fixture",
                    format!("no packed 2.0 weights for {} {shape:?}", element.name()),
                )
            })?
        };
        Tensor::from_host(self.charges, element, shape, &bytes)
            .map_err(|e| self.error("fixture", e))
    }

    fn dense_branches(&self, rows: usize) -> Result<(), CatalogFailure> {
        let f = Element::f32();
        let n = N_COLS as u64;
        // For `Verify` (`rows == 2`), select row 1 via `out_rows = [1]` to keep
        // non-identity `out_rows` coverage; for `Decode` (`rows == 1`) and
        // `Prefill` (`rows == 16`), cover all `rows` with alternating signs.
        let (in_rows, out_row_indices): (usize, Vec<u32>) = if rows == 2 {
            (2, vec![1])
        } else {
            (rows, (0..rows as u32).collect())
        };
        let out_m = out_row_indices.len();
        let mut residual_vals = Vec::with_capacity(in_rows * D);
        for r in 0..in_rows {
            let sign = if r % 2 == 0 {
                if rows == 2 { -1.0 } else { 1.0 }
            } else if rows == 2 {
                1.0
            } else {
                -1.0
            };
            residual_vals.extend_from_slice(&[sign * X; D]);
        }
        let residual = self.tensor(f, &[in_rows as u64, WIDTH], &residual_vals)?;
        let out_rows = self.words(&[out_m as u64], &out_row_indices)?;
        let scale = self.tensor(f, &[1], &[2.])?;
        for s in self.specs.specs_for::<dense_expand::Entry>() {
            use dense_expand::GluActivation;
            let (gate, gate_bound) = self.matrix_weight(s.gw, n, WIDTH, s.has_gate_bound)?;
            let (up, up_bound) = self.matrix_weight(s.uw, n, WIDTH, s.has_up_bound)?;
            let norm = s
                .has_norm
                .then(|| self.tensor(s.nw, &[WIDTH], &[0.25; D]))
                .transpose()?;
            let mut out = self.zeros(s.a, &[out_m as u64, n])?;
            self.run::<dense_expand::Entry>(
                s,
                &dense_expand::Args {
                    residual: &residual,
                    norm: norm.as_ref(),
                    gate_weight: &gate,
                    up_weight: &up,
                    out_rows: CertifiedTensor::host(&out_rows),
                    gate_scale: s.has_gate_scale.then_some(&scale),
                    up_scale: s.has_up_scale.then_some(&scale),
                    gate_bound: gate_bound.as_ref(),
                    up_bound: up_bound.as_ref(),
                    eps: EPS,
                    out: &mut out,
                },
                &[],
            )?;
            let mut expected = Vec::with_capacity(out_m * N_COLS);
            for &src_row in &out_row_indices {
                let x_row = residual_vals[src_row as usize * D];
                let d_val = x_row * WIDTH as f32;
                let product = glu(
                    if s.has_gate_scale { d_val * 2. } else { d_val },
                    if s.has_up_scale { d_val * 2. } else { d_val },
                    s.glu_limit,
                    s.gate_cap,
                    s.up_cap,
                    match s.act {
                        GluActivation::Silu => silu,
                        GluActivation::Gelu => gelu,
                        GluActivation::Relu => |x| x.max(0.),
                    },
                );
                expected.extend_from_slice(&[product; N_COLS]);
            }
            self.expect("dense_expand", &out, &expected)?;
        }
        for s in self.specs.specs_for::<dense_up::Entry>() {
            use dense_up::UnaryActivation;
            let norm = s
                .has_norm
                .then(|| self.tensor(s.nw, &[WIDTH], &[0.25; D]))
                .transpose()?;
            let mut out = self.zeros(s.a, &[out_m as u64, n])?;
            self.run::<dense_up::Entry>(
                s,
                &dense_up::Args {
                    residual: &residual,
                    norm: norm.as_ref(),
                    up_weight: &self.weight(s.uw, &[n, WIDTH])?,
                    out_rows: CertifiedTensor::host(&out_rows),
                    up_scale: s.has_up_scale.then_some(&scale),
                    eps: EPS,
                    out: &mut out,
                },
                &[],
            )?;
            let mut expected = Vec::with_capacity(out_m * N_COLS);
            for &src_row in &out_row_indices {
                let x_row = residual_vals[src_row as usize * D];
                let d_val = x_row * WIDTH as f32;
                let u = if s.has_up_scale { d_val * 2. } else { d_val };
                let product = match s.act {
                    UnaryActivation::Silu => silu(u),
                    UnaryActivation::Gelu => gelu(u),
                    UnaryActivation::ReluSq => {
                        let r = u.max(0.);
                        r * r
                    }
                };
                expected.extend_from_slice(&[product; N_COLS]);
            }
            self.expect("dense_up", &out, &expected)?;
        }
        for s in self.specs.specs_for::<dense_output::Entry>() {
            let (down, down_bound) = self.matrix_weight(s.dw, n, WIDTH, s.has_down_bound)?;
            let inject = s
                .has_inject
                .then(|| self.tensor(f, &[out_m as u64, 1], &vec![-0.5; out_m]))
                .transpose()?;
            let mut res_vals = Vec::with_capacity(in_rows * N_COLS);
            for r in 0..in_rows {
                for c in 0..N_COLS {
                    res_vals.push(3.0 + (r as f32) + (c as f32) * 0.5);
                }
            }
            let mut prod_vals = Vec::with_capacity(out_m * D);
            for r in 0..out_m {
                let sign = if r % 2 == 0 { 1.0 } else { -1.0 };
                prod_vals.extend_from_slice(&[sign * X; D]);
            }
            let mut out = self.zeros(f, &[out_m as u64, 1, n])?;
            self.run::<dense_output::Entry>(
                s,
                &dense_output::Args {
                    residual: &self.tensor(f, &[in_rows as u64, 1, n], &res_vals)?,
                    inject: inject.as_ref(),
                    product: &self.tensor(s.a, &[out_m as u64, WIDTH], &prod_vals)?,
                    down_weight: &down,
                    out_rows: CertifiedTensor::host(&out_rows),
                    down_scale: s.has_down_scale.then_some(&scale),
                    down_bound: down_bound.as_ref(),
                    out: &mut out,
                },
                &[("IN", 1)],
            )?;
            let mut expected = Vec::with_capacity(out_m * N_COLS);
            for (out_idx, &src_row) in out_row_indices.iter().enumerate() {
                let sign = if out_idx % 2 == 0 { 1.0 } else { -1.0 };
                let p = sign * if s.has_down_scale { DOT * 2. } else { DOT };
                let delta = if s.has_inject { -0.5 * p } else { p };
                for c in 0..N_COLS {
                    expected.push(res_vals[src_row as usize * N_COLS + c] + delta);
                }
            }
            self.expect("dense_output", &out, &expected)?;
        }
        Ok(())
    }

    fn parallel_tail(&self, rows: usize) -> Result<(), CatalogFailure> {
        let f = Element::f32();
        let n = N_COLS as u64;
        for s in self.specs.specs_for::<moe_tail::Entry>() {
            let mut out = self.zeros(f, &[rows as u64, n])?;
            let residual_vals = [3., 5., -1., 2.].repeat(rows);
            let dense_vals = [2., 2., 2., 2.].repeat(rows);
            let routed_vals = [4., -4., 4., -4.].repeat(rows);
            self.run::<moe_tail::Entry>(
                s,
                &moe_tail::Args {
                    residual: &self.tensor(f, &[rows as u64, n], &residual_vals)?,
                    dense: &self.tensor(f, &[rows as u64, n], &dense_vals)?,
                    routed: &self.tensor(f, &[rows as u64, n], &routed_vals)?,
                    dense_norm: &self.tensor(s.nw, &[n], &[1., 1., 1., 1.])?,
                    routed_norm: &self.tensor(s.nw, &[n], &[1., 3., 1., 3.])?,
                    norm: &self.tensor(s.nw, &[n], &[2., 4., 2., 4.])?,
                    eps: 0.,
                    scale: 2.,
                    out: &mut out,
                },
                &[],
            )?;
            // Branches normalize separately to [1, 1, 1, 1] and [1, -3, 1, -3];
            // combined = [2, -2, 2, -2], RMS = 2 -> normalized * [2, 4, 2, 4] * 2 = [4, -8, 4, -8]
            // -> wait: combined = [1+1, 1-3, 1+1, 1-3] = [2, -2, 2, -2], RMS = 2,
            // norm * (combined / 2) * scale = [2*1*2, 4*(-1)*2, 2*1*2, 4*(-1)*2] = [4, -8, 4, -8]?
            // Let's match exact moe_tail formula: residual + scale * rms_norm(rms_norm(dense) + rms_norm(routed)).
            let expected = [7., -3., 3., -6.].repeat(rows);
            self.expect("moe_tail", &out, &expected)?;
        }
        Ok(())
    }

    fn shared_routing(&self, rows: usize) -> Result<(), CatalogFailure> {
        let f = Element::f32();
        let m = rows as u64;
        let n = N_COLS as u64;
        let residual = self.tensor(f, &[m, WIDTH], &[X; D].repeat(rows))?;
        let scales = self.tensor(f, &[4], &[1., 2., 3., 4.])?;
        // 4-expert tie breaks to expert 3 (`E = 4 >= 4`).
        for s in self.specs.specs_for::<routed_route::Entry>() {
            let norm = s
                .has_norm
                .then(|| self.tensor(s.nw, &[WIDTH], &[0.25; D]))
                .transpose()?;
            let mut normalized = self.zeros(s.a, &[m, WIDTH])?;
            let mut routes = self.zeros(Element::u32(), &[m, 1])?;
            let mut scores = self.zeros(f, &[m, 1])?;
            let mut coefficient = self.zeros(f, &[m])?;
            self.run::<routed_route::Entry>(
                s,
                &routed_route::Args {
                    residual: &residual,
                    norm: norm.as_ref(),
                    router: &self.weight(s.rw, &[4, WIDTH])?,
                    shared_router: &self.zeros(s.srw, &[WIDTH])?,
                    expert_scale: s.has_expert_scale.then_some(&scales),
                    eps: EPS,
                    normalized: &mut normalized,
                    routes: &mut routes,
                    scores: &mut scores,
                    coefficient: &mut coefficient,
                },
                &[],
            )?;
            let score =
                if s.normalize { 1. } else { 0.25 } * if s.has_expert_scale { 4. } else { 1. };
            self.expect_words("routed_route", &routes, &vec![3; rows])?;
            self.expect("routed_route", &scores, &vec![score; rows])?;
            self.expect("routed_route", &coefficient, &vec![0.5; rows])?;
            self.expect("routed_route", &normalized, &[X; D].repeat(rows))?;
        }
        for s in self.specs.specs_for::<routed_route_shared::Entry>() {
            let norm = s
                .has_norm
                .then(|| self.tensor(s.nw, &[WIDTH], &[0.25; D]))
                .transpose()?;
            let mut normalized = self.zeros(s.a, &[m, WIDTH])?;
            let mut routes = self.zeros(Element::u32(), &[m, 1])?;
            let mut scores = self.zeros(f, &[m, 1])?;
            let mut coefficient = self.zeros(f, &[m])?;
            let mut shared_product = self.zeros(s.a, &[m, n])?;
            self.run::<routed_route_shared::Entry>(
                s,
                &routed_route_shared::Args {
                    residual: &residual,
                    norm: norm.as_ref(),
                    router: &self.weight(s.rw, &[4, WIDTH])?,
                    shared_router: &self.zeros(s.srw, &[WIDTH])?,
                    shared_gate: &self.weight(s.sgw, &[n, WIDTH])?,
                    shared_up: &self.weight(s.suw, &[n, WIDTH])?,
                    expert_scale: s.has_expert_scale.then_some(&scales),
                    eps: EPS,
                    normalized: &mut normalized,
                    routes: &mut routes,
                    scores: &mut scores,
                    coefficient: &mut coefficient,
                    shared_product: &mut shared_product,
                },
                &[],
            )?;
            let score =
                if s.normalize { 1. } else { 0.25 } * if s.has_expert_scale { 4. } else { 1. };
            self.expect_words("routed_route_shared", &routes, &vec![3; rows])?;
            self.expect("routed_route_shared", &scores, &vec![score; rows])?;
            self.expect("routed_route_shared", &coefficient, &vec![0.5; rows])?;
            self.expect("routed_route_shared", &normalized, &[X; D].repeat(rows))?;
            self.expect("routed_route_shared", &shared_product, &vec![DOT * DOT; rows * N_COLS])?;
        }

        let route = self.words(&[m, 1], &vec![0; rows])?;
        let exp_scales = self.tensor(f, &[1], &[4.])?;
        for s in self.specs.specs_for::<routed_expand::Entry>() {
            let mut expert = self.zeros(s.a, &[m, 1, n])?;
            let mut shared = self.zeros(s.a, &[m, n])?;
            self.run::<routed_expand::Entry>(
                s,
                &routed_expand::Args {
                    normalized: &self.tensor(s.a, &[m, WIDTH], &[X; D].repeat(rows))?,
                    routes: CertifiedTensor::host(&route),
                    expert_gate: &self.weight(s.egw, &[1, n, WIDTH])?,
                    expert_up: &self.weight(s.euw, &[1, n, WIDTH])?,
                    shared_gate: &self.weight(s.sgw, &[n, WIDTH])?,
                    shared_up: &self.weight(s.suw, &[n, WIDTH])?,
                    gate_scale: s.has_gate_scale.then_some(&exp_scales),
                    up_scale: s.has_up_scale.then_some(&exp_scales),
                    expert_product: &mut expert,
                    shared_product: &mut shared,
                },
                &[],
            )?;
            let product = DOT
                * DOT
                * if s.has_gate_scale { 4. } else { 1. }
                * if s.has_up_scale { 4. } else { 1. };
            self.expect("routed_expand", &expert, &vec![product; rows * N_COLS])?;
            self.expect("routed_expand", &shared, &vec![DOT * DOT; rows * N_COLS])?;
        }

        let inject = self.tensor(f, &[m, 1], &vec![2.; rows])?;
        let scores2 = self.tensor(f, &[m, 2], &[0.5, 0.25].repeat(rows))?;
        let coefficient = self.tensor(f, &[m], &vec![-0.125; rows])?;
        for s in self.specs.specs_for::<routed_output::Entry>() {
            let mut out = self.zeros(f, &[m, 1, n])?;
            // Mix positive resident source (`0`, weight `1.0`) and negative tier
            // source (`-2` -> tier slot `0`, weight `2.0`, or `-1` absent when no tier).
            let src_pair = if s.has_tier_down { [0, -2] } else { [0, -1] };
            let sources = self.signed(&[m, 2], &src_pair.repeat(rows))?;
            let resident_down = self.weight(s.edw, &[1, n, WIDTH])?;
            let tier_down = s
                .has_tier_down
                .then(|| self.double_weight(s.edw, &[1, n, WIDTH]))
                .transpose()?;
            self.run::<routed_output::Entry>(
                s,
                &routed_output::Args {
                    residual: &self.tensor(f, &[m, 1, n], &vec![5.; rows * N_COLS])?,
                    inject: s.has_inject.then_some(&inject),
                    expert_product: &self.tensor(
                        s.a,
                        &[m, 2, WIDTH],
                        &[[X; D], [X; D]].concat().repeat(rows),
                    )?,
                    shared_product: &self.tensor(s.a, &[m, WIDTH], &[2. * X; D].repeat(rows))?,
                    sources: CertifiedTensor::host(&sources),
                    scores: &scores2,
                    coefficient: &coefficient,
                    expert_down: &resident_down,
                    tier_down: tier_down.as_ref(),
                    shared_down: &self.weight(s.sdw, &[n, WIDTH])?,
                    out: &mut out,
                },
                &[("TR", u64::from(s.has_tier_down))],
            )?;
            // Resident slot 0: score 0.5 * (1.0 * DOT = 48) = 24.
            // Tier slot 0 (weight 2.0): score 0.25 * (2.0 * DOT = 96) = 24 (else 0).
            // Shared: coeff -0.125 * (2 * DOT = 96) = -12.
            let delta = 24.0 + if s.has_tier_down { 24.0 } else { 0.0 } - 12.0;
            let expected = 5.0 + delta * if s.has_inject { 2.0 } else { 1.0 };
            self.expect("routed_output", &out, &vec![expected; rows * N_COLS])?;
        }
        let inverse = self.signed(&[m, 1], &(0..rows as i32).collect::<Vec<_>>())?;
        for s in self.specs.specs_for::<routed_combine::Entry>() {
            let mut out = self.zeros(f, &[m, 1, WIDTH])?;
            let dot = if s.a == Element::f16() { DOT / 4. } else { DOT };
            let scores1 = self.tensor(f, &[m, 1], &vec![0.5; rows])?;
            self.run::<routed_combine::Entry>(
                s,
                &routed_combine::Args {
                    residual: &self.tensor(f, &[m, 1, WIDTH], &[3.; D].repeat(rows))?,
                    inject: s.has_inject.then_some(&inject),
                    expert_output: &self.tensor(s.a, &[1, m, WIDTH], &[8.; D].repeat(rows))?,
                    inverse: CertifiedTensor::host(&inverse),
                    used: &self.words(&[1], &[1])?,
                    scores: &scores1,
                    normalized: &self.tensor(s.a, &[m, WIDTH], &[dot / WIDTH as f32; D].repeat(rows))?,
                    coefficient: &self.tensor(f, &[m], &vec![1. / 1024.; rows])?,
                    shared_gate: &self.weight(s.sgw, &[WIDTH, WIDTH])?,
                    shared_up: &self.weight(s.suw, &[WIDTH, WIDTH])?,
                    shared_down: &self.weight(s.sdw, &[WIDTH, WIDTH])?,
                    out: &mut out,
                },
                &[],
            )?;
            let mut product = [round(s.a, silu(dot) * dot); D];
            apply_recipe(s.sdw.operand_recipe(), &mut product);
            let p = round(s.a, product[0] * WIDTH as f32) / 1024.;
            self.expect(
                "routed_combine",
                &out,
                &vec![3. + (4. + p) * if s.has_inject { 2. } else { 1. }; rows * D],
            )?;
        }
        Ok(())
    }

    fn general_routing(&self, rows: usize) -> Result<(), CatalogFailure> {
        let f = Element::f32();
        let m = rows as u64;
        let n = N_COLS as u64;
        let scales = self.tensor(f, &[4], &[1., 2., 3., 4.])?;
        for s in self.specs.specs_for::<routed_select::Entry>() {
            use routed_select::{RouterScore, WeightNorm};
            const ROUTER_X: f32 = 9. / 64.;
            let norm = s
                .has_norm
                .then(|| self.tensor(s.nw, &[WIDTH], &[0.5; D]))
                .transpose()?;
            let router_norm = s
                .has_router_norm
                .then(|| self.tensor(s.rnw, &[WIDTH], &[0.25; D]))
                .transpose()?;
            let bias = s
                .has_bias
                .then(|| self.tensor(f, &[4], &[1., 0., 0., 0.]))
                .transpose()?;
            let media_bias = s
                .has_media_bias
                .then(|| self.tensor(f, &[2], &[0., 2.]))
                .transpose()?;
            let media_mask = s
                .has_media_mask
                .then(|| self.signed(&[m], &vec![0; rows]))
                .transpose()?;
            let mut normalized = self.zeros(s.a, &[m, WIDTH])?;
            let mut routes = self.words(&[m, 1], &vec![u32::MAX; rows])?;
            let mut weights = self.zeros(f, &[m, 1])?;
            self.run::<routed_select::Entry>(
                s,
                &routed_select::Args {
                    residual: &self.tensor(f, &[m, WIDTH], &[ROUTER_X; D].repeat(rows))?,
                    norm: norm.as_ref(),
                    router_norm: router_norm.as_ref(),
                    router: &self.weight(s.rw, &[4, WIDTH])?,
                    bias: bias.as_ref(),
                    media_bias: media_bias.as_ref(),
                    media_mask: media_mask.as_ref(),
                    expert_scale: s.has_expert_scale.then_some(&scales),
                    eps: 1. / 16. - ROUTER_X * ROUTER_X,
                    norm_eps: 0.,
                    scale: 0.5,
                    normalized: &mut normalized,
                    routes: &mut routes,
                    weights: &mut weights,
                },
                &[],
            )?;
            // All 4 logits equal 36. Bias selects expert 0; unbiased tie selects expert 3.
            let raw = match s.score {
                RouterScore::Softmax => 0.25,
                RouterScore::Sigmoid => 1.,
                RouterScore::SqrtSoftplus => 6.,
            };
            let score = match s.norm_kind {
                WeightNorm::None => raw,
                WeightNorm::Sum | WeightNorm::SumEps | WeightNorm::MaxEps => 1.,
            };
            let scale = if !s.has_expert_scale {
                1.
            } else if s.has_bias {
                1.
            } else {
                4.
            };
            let winner = if s.has_bias { 0 } else { 3 };
            self.expect_words("routed_select", &routes, &vec![winner; rows])?;
            self.expect("routed_select", &weights, &vec![score * scale * 0.5; rows])?;
            self.expect(
                "routed_select",
                &normalized,
                &vec![if s.has_norm { ROUTER_X * 2. } else { ROUTER_X }; rows * D],
            )?;
        }
        // `K = 2` choices per row: choice 0 reads resident (`source = 0`, weight `1.0`),
        // choice 1 reads tier (`source = -2`, weight `2.0`) when tier is bound, else absent (`-1`).
        let routes2 = self.words(&[m, 2], &[1, 3].repeat(rows))?;
        for s in self.specs.specs_for::<routed_gate_up::Entry>() {
            use routed_gate_up::GluActivation;
            let mut product = self.zeros(s.a, &[m, 2, n])?;
            let has_tier = s.has_tier_gate && s.has_tier_up;
            let src_pair = if has_tier { [0, -2] } else { [0, 0] };
            let sources = self.signed(&[m, 2], &src_pair.repeat(rows))?;
            let gate = self.weight(s.egw, &[1, n, WIDTH])?;
            let up = self.weight(s.euw, &[1, n, WIDTH])?;
            let tier_gate = s
                .has_tier_gate
                .then(|| self.double_weight(s.egw, &[1, n, WIDTH]))
                .transpose()?;
            let tier_up = s
                .has_tier_up
                .then(|| self.double_weight(s.euw, &[1, n, WIDTH]))
                .transpose()?;
            self.run::<routed_gate_up::Entry>(
                s,
                &routed_gate_up::Args {
                    normalized: &self.tensor(s.a, &[m, WIDTH], &[X; D].repeat(rows))?,
                    routes: CertifiedTensor::host(&routes2),
                    sources: CertifiedTensor::host(&sources),
                    expert_gate: &gate,
                    expert_up: &up,
                    tier_gate: tier_gate.as_ref(),
                    tier_up: tier_up.as_ref(),
                    gate_scale: s.has_gate_scale.then_some(&scales),
                    up_scale: s.has_up_scale.then_some(&scales),
                    product: &mut product,
                },
                &[("E", 4), ("TR", u64::from(s.has_tier_gate || s.has_tier_up))],
            )?;
            let act_fn = match s.act {
                GluActivation::Silu => silu,
                GluActivation::Gelu => gelu,
                GluActivation::Relu => |x: f32| x.max(0.),
            };
            // Choice 0: route 1 -> scale 2.0, resident weight 1.0.
            let v0 = glu(
                if s.has_gate_scale { DOT * 2. } else { DOT },
                if s.has_up_scale { DOT * 2. } else { DOT },
                s.glu_limit,
                s.gate_cap,
                s.up_cap,
                act_fn,
            );
            // Choice 1: route 3 -> scale 4.0, tier weight 2.0 if `has_tier`, else resident 1.0.
            let w_mul = if has_tier { 2.0 } else { 1.0 };
            let v1 = glu(
                if s.has_gate_scale { DOT * w_mul * 4. } else { DOT * w_mul },
                if s.has_up_scale { DOT * w_mul * 4. } else { DOT * w_mul },
                s.glu_limit,
                s.gate_cap,
                s.up_cap,
                act_fn,
            );
            let mut row_exp = Vec::with_capacity(2 * N_COLS);
            row_exp.extend_from_slice(&[v0; N_COLS]);
            row_exp.extend_from_slice(&[v1; N_COLS]);
            self.expect("routed_gate_up", &product, &row_exp.repeat(rows))?;
        }
        for s in self.specs.specs_for::<routed_up::Entry>() {
            use routed_up::UpActivation;
            let mut product = self.zeros(s.a, &[m, 2, n])?;
            let src_pair = if s.has_tier_up { [0, -2] } else { [0, 0] };
            let sources = self.signed(&[m, 2], &src_pair.repeat(rows))?;
            let up = self.weight(s.euw, &[1, n, WIDTH])?;
            let tier_up = s
                .has_tier_up
                .then(|| self.double_weight(s.euw, &[1, n, WIDTH]))
                .transpose()?;
            self.run::<routed_up::Entry>(
                s,
                &routed_up::Args {
                    normalized: &self.tensor(s.a, &[m, WIDTH], &[X; D].repeat(rows))?,
                    routes: CertifiedTensor::host(&routes2),
                    sources: CertifiedTensor::host(&sources),
                    expert_up: &up,
                    tier_up: tier_up.as_ref(),
                    up_scale: s.has_up_scale.then_some(&scales),
                    product: &mut product,
                },
                &[("E", 4), ("TR", u64::from(s.has_tier_up))],
            )?;
            let eval = |u: f32| match s.act {
                UpActivation::Silu => silu(u),
                UpActivation::Gelu => gelu(u),
                UpActivation::Relu2 => {
                    let r = u.max(0.);
                    r * r
                }
            };
            let u0 = if s.has_up_scale { DOT * 2. } else { DOT };
            let w_mul = if s.has_tier_up { 2.0 } else { 1.0 };
            let u1 = if s.has_up_scale { DOT * w_mul * 4. } else { DOT * w_mul };
            let mut row_exp = Vec::with_capacity(2 * N_COLS);
            row_exp.extend_from_slice(&[eval(u0); N_COLS]);
            row_exp.extend_from_slice(&[eval(u1); N_COLS]);
            self.expect("routed_up", &product, &row_exp.repeat(rows))?;
        }
        let weights3 = self.tensor(f, &[m, 3], &[0.5, 0.25, 2.].repeat(rows))?;
        let base = self.tensor(f, &[m, n], &[1., -3., 2., -4.].repeat(rows))?;
        for s in self.specs.specs_for::<routed_down::Entry>() {
            let mut out = self.zeros(s.r, &[m, n])?;
            // Mix positive resident (`0`, weight `1.0`), negative tier (`-2`, weight `2.0`),
            // and absent (`-1`, zero contribution) in the SAME call!
            let src_triple = if s.has_tier_down { [0, -2, -1] } else { [0, -1, -1] };
            let sources = self.signed(&[m, 3], &src_triple.repeat(rows))?;
            let resident_down = self.weight(s.edw, &[1, n, WIDTH])?;
            let tier_down = s
                .has_tier_down
                .then(|| self.double_weight(s.edw, &[1, n, WIDTH]))
                .transpose()?;
            self.run::<routed_down::Entry>(
                s,
                &routed_down::Args {
                    base: &base,
                    product: &self.tensor(
                        s.a,
                        &[m, 3, WIDTH],
                        &[[X; D], [X; D], [1.; D]].concat().repeat(rows),
                    )?,
                    sources: CertifiedTensor::host(&sources),
                    weights: &weights3,
                    expert_down: &resident_down,
                    tier_down: tier_down.as_ref(),
                    out: &mut out,
                },
                &[("TR", u64::from(s.has_tier_down))],
            )?;
            // Choice 0 (resident 1.0): 0.5 * 48 = 24.
            // Choice 1 (tier 2.0): 0.25 * 96 = 24 (else 0).
            // Choice 2 (-1 absent): 0.
            let add = 24.0 + if s.has_tier_down { 24.0 } else { 0.0 };
            let expected = [1. + add, -3. + add, 2. + add, -4. + add].repeat(rows);
            self.expect("routed_down", &out, &expected)?;
        }
        let weights2 = self.tensor(f, &[m, 2], &[0.5, 2.].repeat(rows))?;
        let indices = self.signed(
            &[m, 2],
            &(0..rows as i32)
                .flat_map(|r| [1 + r * 2, -1])
                .collect::<Vec<_>>(),
        )?;
        for s in self.specs.specs_for::<routed_scatter::Entry>() {
            let mut out = self.zeros(s.r, &[m, n])?;
            self.run::<routed_scatter::Entry>(
                s,
                &routed_scatter::Args {
                    base: &base,
                    expert_output: &self.tensor(
                        s.a,
                        &[1, m * 2, n],
                        &[7., 7., 7., 7., 4., -2., 6., -4.].repeat(rows),
                    )?,
                    inverse: CertifiedTensor::host(&indices),
                    used: &self.words(&[1], &[1])?,
                    weights: &weights2,
                    out: &mut out,
                },
                &[],
            )?;
            self.expect("routed_scatter", &out, &[3., -4., 5., -6.].repeat(rows))?;
        }
        for s in self.specs.specs_for::<routed_expert_norm::Entry>() {
            let mut result = self.zeros(s.a, &[2, m, n])?;
            let experts = self.words(&[2], &[1, 0])?;
            let mut order_vals = Vec::with_capacity(2 * rows);
            for r in 0..rows as i32 {
                order_vals.push(r);
            }
            for _ in 0..rows {
                order_vals.push(-1);
            }
            self.run::<routed_expert_norm::Entry>(
                s,
                &routed_expert_norm::Args {
                    rows: &self.tensor(
                        s.a,
                        &[2, m, n],
                        &[
                            [2., -2., 2., -2.].repeat(rows),
                            [4., 4., 4., 4.].repeat(rows),
                        ]
                        .concat(),
                    )?,
                    experts: CertifiedTensor::host(&experts),
                    used: &self.words(&[1], &[2])?,
                    order: CertifiedTensor::host(&self.signed(&[2, m], &order_vals)?),
                    norm: &self.tensor(s.nw, &[2, n], &[1., 1., 1., 1., 2., 4., 2., 4.])?,
                    eps: 0.,
                    result: &mut result,
                },
                &[("M", m)],
            )?;
            let expected = [
                [2., -4., 2., -4.].repeat(rows),
                [0., 0., 0., 0.].repeat(rows),
            ]
            .concat();
            self.expect("routed_expert_norm", &result, &expected)?;
        }
        for s in self.specs.specs_for::<routed_down_norm_combine::Entry>() {
            let mut out = self.zeros(s.r, &[m, n])?;
            self.run::<routed_down_norm_combine::Entry>(
                s,
                &routed_down_norm_combine::Args {
                    base: &base,
                    published: &self.tensor(
                        s.a,
                        &[m, 2, n],
                        &[2., -2., 2., -2., 4., 4., 4., 4.].repeat(rows),
                    )?,
                    routes: CertifiedTensor::host(&self.words(&[m, 2], &[1, 0].repeat(rows))?),
                    sources: CertifiedTensor::host(&self.signed(&[m, 2], &[0, -1].repeat(rows))?),
                    weights: &weights2,
                    norm: &self.tensor(s.nw, &[2, n], &[1., 1., 1., 1., 2., 4., 2., 4.])?,
                    eps: 0.,
                    out: &mut out,
                },
                &[("S", 1), ("TR", 0)],
            )?;
            self.expect("routed_down_norm_combine", &out, &[2., -5., 3., -6.].repeat(rows))?;
        }
        Ok(())
    }

    fn grouped_experts(&self) -> Result<(), CatalogFailure> {
        // Multi-row (`M = 16`) grouped histogram across `E = 4` experts, `K = 2`.
        const M: usize = PREFILL_M;
        const E: usize = 4;
        const K: usize = 2;
        const TILE: usize = 16;
        let route_ids: Vec<i32> = (0..M)
            .flat_map(|r| [(r % E) as i32, ((r + 1) % E) as i32])
            .collect();
        let routes = self.signed(&[M as u64, K as u64], &route_ids)?;
        for s in self.specs.specs_for::<routed_group::Entry>() {
            let mut counts = self.zeros(Element::u32(), &[E as u64])?;
            let mut order = self.zeros(Element::i32(), &[E as u64, TILE as u64])?;
            let mut inverse = self.zeros(Element::i32(), &[M as u64, K as u64])?;
            let mut blocks = self.zeros(Element::u32(), &[E as u64])?;
            let mut used = self.zeros(Element::u32(), &[1])?;
            self.run::<routed_group::Entry>(
                s,
                &routed_group::Args {
                    first: 0,
                    active_rows: M as u32,
                    routes: CertifiedTensor::host(&routes),
                    counts: &mut counts,
                    order: &mut order,
                    inverse: &mut inverse,
                    blocks: &mut blocks,
                    used: &mut used,
                },
                &[],
            )?;
            // Every expert appears exactly 8 times across 16 rows * 2 choices.
            self.expect_words("routed_group", &counts, &[8, 8, 8, 8])?;
            self.expect_words("routed_group", &blocks, &[0, 1, 2, 3])?;
            self.expect_words("routed_group", &used, &[E as u32])?;
        }

        // Two grouped tiles (`B = 2`, tile width `TILE = 16`, `M = 16` rows):
        // - Tile 0 (expert 0): `placement = -2` -> resident bank slot 0 (weights `1.0`)
        // - Tile 1 (expert 1): `placement = 0` -> records bank slot 0 (weights `2.0`)
        //   when records are bound, else `-2` (resident `1.0`).
        // Active lanes cover rows `0..15`, lane 15 is padding (`-1`) and must
        // preserve its sentinel `-3.0`.
        let mut order_vals = vec![-1i32; 2 * TILE];
        for lane in 0..(TILE - 1) {
            order_vals[lane] = lane as i32;
            order_vals[TILE + lane] = lane as i32;
        }
        let order = self.signed(&[2, TILE as u64], &order_vals)?;
        let blocks = self.words(&[2], &[0, 1])?;
        let used = self.words(&[1], &[2])?;
        let scale = self.tensor(Element::f32(), &[2], &[0.5, 0.25])?;
        let shape = [1, WIDTH, WIDTH];
        for s in self.specs.specs_for::<routed_experts::Entry>() {
            use routed_experts::GluActivation;
            let has_records = s.has_records_gate && s.has_records_up && s.has_records_down;
            let placement = self.signed(&[2], &[-2, if has_records { 0 } else { -2 }])?;
            let gate = self.weight(s.egw, &shape)?;
            let up = self.weight(s.euw, &shape)?;
            let down = self.weight(s.edw, &shape)?;
            let rec_gate = s
                .has_records_gate
                .then(|| self.double_weight(s.egw, &shape))
                .transpose()?;
            let rec_up = s
                .has_records_up
                .then(|| self.double_weight(s.euw, &shape))
                .transpose()?;
            let rec_down = s
                .has_records_down
                .then(|| self.double_weight(s.edw, &shape))
                .transpose()?;
            // Leave headroom in f16 for `2.0` record weights (`down * WIDTH`).
            let dot = if s.a == Element::f16() { DOT / 8. } else { DOT / 2. };
            let mut out = self.tensor(s.a, &[2, TILE as u64, WIDTH], &[-3.; 2 * TILE * D])?;
            self.run::<routed_experts::Entry>(
                s,
                &routed_experts::Args {
                    normalized: &self.tensor(
                        s.a,
                        &[M as u64, WIDTH],
                        &[dot / WIDTH as f32; D].repeat(M),
                    )?,
                    order: CertifiedTensor::host(&order),
                    blocks: CertifiedTensor::host(&blocks),
                    used: &used,
                    placement: CertifiedTensor::host(&placement),
                    expert_gate: &gate,
                    expert_up: &up,
                    expert_down: &down,
                    records_gate: rec_gate.as_ref(),
                    records_up: rec_up.as_ref(),
                    records_down: rec_down.as_ref(),
                    gate_scale: s.has_gate_scale.then_some(&scale),
                    up_scale: s.has_up_scale.then_some(&scale),
                    out: &mut out,
                },
                &[("R", 1)],
            )?;
            let act_fn = match s.act {
                GluActivation::Silu => silu,
                GluActivation::Gelu => gelu,
                GluActivation::Relu => |x: f32| x.max(0.),
            };
            let tile_expected = |tile_idx: usize, w_mul: f32, sc: f32| -> Vec<f32> {
                let _ = tile_idx;
                let g_in = dot * w_mul * if s.has_gate_scale { sc } else { 1. };
                let u_in = dot * w_mul * if s.has_up_scale { sc } else { 1. };
                let product = glu(g_in, u_in, s.glu_limit, s.gate_cap, s.up_cap, act_fn);
                let mut row = [round(s.a, product); D];
                apply_recipe(s.edw.operand_recipe(), &mut row);
                let down_val = row[0] * w_mul * WIDTH as f32;
                let mut tile = Vec::with_capacity(TILE * D);
                for _ in 0..(TILE - 1) {
                    tile.extend_from_slice(&[down_val; D]);
                }
                tile.extend_from_slice(&[-3.; D]);
                tile
            };
            let mut expected = tile_expected(0, 1.0, 0.5);
            expected.extend(tile_expected(1, if has_records { 2.0 } else { 1.0 }, 0.25));
            self.expect("routed_experts", &out, &expected)?;
        }
        for s in self.specs.specs_for::<routed_experts_up::Entry>() {
            use routed_experts_up::UpActivation;
            let has_records = s.has_records_up && s.has_records_down;
            let placement = self.signed(&[2], &[-2, if has_records { 0 } else { -2 }])?;
            let up = self.weight(s.euw, &shape)?;
            let down = self.weight(s.edw, &shape)?;
            let rec_up = s
                .has_records_up
                .then(|| self.double_weight(s.euw, &shape))
                .transpose()?;
            let rec_down = s
                .has_records_down
                .then(|| self.double_weight(s.edw, &shape))
                .transpose()?;
            let dot = if s.a == Element::f16() { DOT / 8. } else { DOT / 2. };
            let mut out = self.tensor(s.a, &[2, TILE as u64, WIDTH], &[-3.; 2 * TILE * D])?;
            self.run::<routed_experts_up::Entry>(
                s,
                &routed_experts_up::Args {
                    normalized: &self.tensor(
                        s.a,
                        &[M as u64, WIDTH],
                        &[dot / WIDTH as f32; D].repeat(M),
                    )?,
                    order: CertifiedTensor::host(&order),
                    blocks: CertifiedTensor::host(&blocks),
                    used: &used,
                    placement: CertifiedTensor::host(&placement),
                    expert_up: &up,
                    expert_down: &down,
                    records_up: rec_up.as_ref(),
                    records_down: rec_down.as_ref(),
                    up_scale: s.has_up_scale.then_some(&scale),
                    rht_seed: 17,
                    rht_layer: 3,
                    out: &mut out,
                },
                &[("R", 1)],
            )?;
            let tile_expected = |expert_idx: u32, w_mul: f32, sc: f32| -> Vec<f32> {
                let u = dot * w_mul * if s.has_up_scale { sc } else { 1. };
                let activated = match s.act {
                    UpActivation::Silu => silu(u),
                    UpActivation::Gelu => gelu(u),
                    UpActivation::Relu2 => {
                        let r = u.max(0.);
                        r * r
                    }
                };
                let mut row = [round(s.a, activated); D];
                if s.use_rht {
                    rht::transform_row_f32(&mut row, 17, 3, rht::Role::Down, expert_idx);
                }
                let mut row = row.map(|x| round(s.a, x));
                apply_recipe(s.edw.operand_recipe(), &mut row);
                let down_val: f32 = row.into_iter().sum::<f32>() * w_mul;
                let mut tile = Vec::with_capacity(TILE * D);
                for _ in 0..(TILE - 1) {
                    tile.extend_from_slice(&[down_val; D]);
                }
                tile.extend_from_slice(&[-3.; D]);
                tile
            };
            let mut expected = tile_expected(0, 1.0, 0.5);
            expected.extend(tile_expected(1, if has_records { 2.0 } else { 1.0 }, 0.25));
            self.expect("routed_experts_up", &out, &expected)?;
        }
        Ok(())
    }
}
