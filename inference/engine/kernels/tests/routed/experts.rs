//! Compare decode and grouped execution with projections over independently
//! decoded packet values. The exact contract keeps F32 accumulation and the
//! explicit activation publications in the source.
use super::*;
use bound::{Float, Form, Library, Products};
use magnitude_kernels::entries::{routed_combine, routed_expand, routed_experts, routed_output};
use registry::OperandRecipe;
use seismic::BackendName;
fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// The SiLU gated product of the scaled F32 accumulators, each
/// publication rounded by `round`.
fn glu(gate: f32, up: f32, round: fn(f32) -> f32) -> f32 {
    round(silu(round(gate)) * round(up))
}

/// Weights and inputs of one routed block at real packed representations.
struct Routed {
    hidden: usize,
    choices: usize,
    features: usize,
    shared: usize,
    expert_gate: Vec<f32>,
    expert_up: Vec<f32>,
    expert_down: Vec<f32>,
    shared_gate: Vec<f32>,
    shared_up: Vec<f32>,
    shared_down: Vec<f32>,
    /// Per-expert factors of the choices' gate and up accumulators (empty:
    /// the absent ports).
    gate_scale: Vec<f32>,
    up_scale: Vec<f32>,
    /// Whether the expert and shared gate/up and down weights take their
    /// rows as quantized operands (`operands::recipe_rows`).
    recipes: Recipes,
}

#[derive(Clone, Copy)]
struct Recipes {
    expert_gate_up: OperandRecipe,
    expert_down: OperandRecipe,
    shared_gate_up: OperandRecipe,
    shared_down: OperandRecipe,
}

impl Recipes {
    /// The recipes of weights of the representations (expert gate, up and
    /// down; shared gate, up and down) as the registry gives them.
    fn of(representations: [&str; 6]) -> Self {
        let recipe =
            |name: &str| registry::representation_info(registry::representation(name).unwrap()).operands;
        let pair = |gate: &str, up: &str| {
            assert_eq!(recipe(gate), recipe(up), "a gate and its up share their operands");
            recipe(gate)
        };
        Self {
            expert_gate_up: pair(representations[0], representations[1]),
            expert_down: recipe(representations[2]),
            shared_gate_up: pair(representations[3], representations[4]),
            shared_down: recipe(representations[5]),
        }
    }
}

/// `accumulator` times expert `expert`'s factor in `scales` (unchanged when
/// the port is absent).
fn scaled(scales: &[f32], expert: usize, accumulator: f32) -> f32 {
    scales
        .get(expert)
        .map_or(accumulator, |scale| accumulator * scale)
}

/// Per-row inputs of the projections: normalized rows, routes, scores and
/// the shared coefficient.
struct Routing {
    rows: usize,
    residual: Vec<f32>,
    normalized: Vec<f32>,
    routes: Vec<i32>,
    scores: Vec<f32>,
    coefficient: Vec<f32>,
}

impl Routed {
    /// (expert product [M, K, F], shared product [M, S]) with `round` applied
    /// to each published product.
    fn expand(&self, routing: &Routing, round: fn(f32) -> f32) -> (Vec<f32>, Vec<f32>) {
        let (h, k, f, s) = (self.hidden, self.choices, self.features, self.shared);
        let rows = parallel(routing.rows, |m| {
            let normalized = &routing.normalized[m * h..(m + 1) * h];
            let x = operands::recipe_rows(normalized, h, self.recipes.expert_gate_up);
            let expert = (0..k)
                .flat_map(|choice| {
                    let e = routing.routes[m * k + choice] as usize;
                    (0..f).map(move |feature| (e, feature))
                })
                .map(|(e, feature)| {
                    let row = (e * f + feature) * h;
                    let gate = scaled(&self.gate_scale, e, dot(&x, &self.expert_gate[row..row + h]));
                    let up = scaled(&self.up_scale, e, dot(&x, &self.expert_up[row..row + h]));
                    glu(gate, up, round)
                })
                .collect::<Vec<_>>();
            let x = operands::recipe_rows(normalized, h, self.recipes.shared_gate_up);
            let shared = (0..s)
                .map(|feature| {
                    let gate = dot(&x, &self.shared_gate[feature * h..(feature + 1) * h]);
                    let up = dot(&x, &self.shared_up[feature * h..(feature + 1) * h]);
                    glu(gate, up, round)
                })
                .collect::<Vec<_>>();
            (expert, shared)
        });
        let (expert, shared): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        (expert.concat(), shared.concat())
    }

    /// Each choice's product row and each shared product row as its down
    /// projection takes it.
    fn down_rows(&self, expert: &[f32], shared: &[f32]) -> (Vec<f32>, Vec<f32>) {
        (
            operands::recipe_rows(expert, self.features, self.recipes.expert_down),
            operands::recipe_rows(shared, self.shared, self.recipes.shared_down),
        )
    }

    fn output(&self, routing: &Routing, expert: &[f32], shared: &[f32], round: fn(f32) -> f32) -> Vec<f32> {
        let (h, k, f, s) = (self.hidden, self.choices, self.features, self.shared);
        let (expert, shared) = &self.down_rows(expert, shared);
        parallel(routing.rows, |m| {
            (0..h)
                .map(|column| {
                    let mut selected = 0.0f32;
                    for choice in 0..k {
                        let e = routing.routes[m * k + choice] as usize;
                        let row = (e * h + column) * f;
                        let product = &expert[(m * k + choice) * f..(m * k + choice + 1) * f];
                        let published = round(dot(product, &self.expert_down[row..row + f]));
                        selected = routing.scores[m * k + choice].mul_add(published, selected);
                    }
                    let down = round(dot(
                        &shared[m * s..(m + 1) * s],
                        &self.shared_down[column * s..(column + 1) * s],
                    ));
                    routing.residual[m * h + column] + selected + down * routing.coefficient[m]
                })
                .collect::<Vec<_>>()
        })
        .concat()
    }

    /// The bounds of [`Routed::expand`]'s published products (expert,
    /// shared), each publication rounded to `output`, against a native that
    /// multiplies each weight in F32 over the same rows. Each
    /// gate and up sum is held to its form's bound, scaled in F32 and
    /// published; the SiLU product carries both errors through SiLU's slope,
    /// each side's evaluation, the F32 product and one more publication
    /// ([`bound::silu_product_between`]), `backend` the native's.
    fn expand_bounds(&self, routing: &Routing, output: Float, backend: BackendName) -> (Vec<f64>, Vec<f64>) {
        let (h, k, f, s) = (self.hidden, self.choices, self.features, self.shared);
        let side = |form: Form, x: &[f32], row: &[f32], scale: Option<f32>| {
            let (acc, sums) = (dot(x, row), form.sums(&Products::of(x, row)));
            let (value, difference) = match scale {
                Some(scale) => (
                    acc * scale,
                    Float::F32.rounded(f64::from(scale.abs()) * sums, acc * scale),
                ),
                None => (acc, sums),
            };
            let published = publish(output, value);
            (published, output.rounded(difference, published))
        };
        let (native, host) = (Library::of(backend), Library::of(BackendName::Cpu));
        let glu = |(g, gate): (f32, f64), (u, up): (f32, f64)| {
            let a = silu(g);
            let value = publish(output, a * u);
            bound::silu_product_between(output, (&native, &host), (g, gate), (u, up), (a, value))
        };
        let rows = parallel(routing.rows, |m| {
            let normalized = &routing.normalized[m * h..(m + 1) * h];
            let x = operands::recipe_rows(normalized, h, self.recipes.expert_gate_up);
            let expert = (0..k)
                .flat_map(|choice| {
                    let e = routing.routes[m * k + choice] as usize;
                    (0..f).map(move |feature| (e, feature))
                })
                .map(|(e, feature)| {
                    let row = (e * f + feature) * h;
                    glu(
                        side(
                            Form::F32,
                            &x,
                            &self.expert_gate[row..row + h],
                            self.gate_scale.get(e).copied(),
                        ),
                        side(
                            Form::F32,
                            &x,
                            &self.expert_up[row..row + h],
                            self.up_scale.get(e).copied(),
                        ),
                    )
                })
                .collect::<Vec<_>>();
            let x = operands::recipe_rows(normalized, h, self.recipes.shared_gate_up);
            let shared = (0..s)
                .map(|feature| {
                    let row = feature * h..(feature + 1) * h;
                    glu(
                        side(Form::F32, &x, &self.shared_gate[row.clone()], None),
                        side(Form::F32, &x, &self.shared_up[row], None),
                    )
                })
                .collect::<Vec<_>>();
            (expert, shared)
        });
        let (expert, shared): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        (expert.concat(), shared.concat())
    }

    /// The bounds of [`Routed::output`], each down projection published in
    /// `output`, against a native that multiplies each weight in its form of
    /// `forms` over products within `expert_bound` and `shared_bound` of
    /// `expert` and `shared` (zero where it reads these products). Each
    /// published down projection is held to its form's bound plus its
    /// inputs' carried through the weight row; the combination
    /// `residual + Σ score·down + coefficient·shared` of K + 2 terms is an
    /// F32 sum on both sides, each within `γ_{K+2}` of the exact one.
    fn output_bounds(
        &self,
        routing: &Routing,
        (expert, shared): (&[f32], &[f32]),
        (expert_bound, shared_bound): (&[f64], &[f64]),

        output: Float,
    ) -> Vec<f64> {
        let (h, k, f, s) = (self.hidden, self.choices, self.features, self.shared);
        // An NVFP4 down operand re-quantizes its products, which a
        // perturbation can move by a whole step: outside this model.
        assert!(
            !(self.recipes.expert_down != OperandRecipe::Rounded && expert_bound.iter().any(|b| *b != 0.0)
                || self.recipes.shared_down != OperandRecipe::Rounded
                    && shared_bound.iter().any(|b| *b != 0.0)),
            "a carried product bound through an NVFP4 down operand"
        );
        let (expert, shared) = &self.down_rows(expert, shared);
        let gamma = bound::gamma(k + 2);
        let published = |form: Form, x: &[f32], row: &[f32], carried: &[f64]| {
            let value = publish(output, dot(x, row));
            let carried = row
                .iter()
                .zip(carried)
                .map(|(w, b)| f64::from(w.abs()) * b)
                .sum::<f64>();
            (
                value,
                output.rounded(form.sums(&Products::of(x, row)) + carried, value),
            )
        };
        parallel(routing.rows, |m| {
            (0..h)
                .map(|column| {
                    let mut magnitude = f64::from(routing.residual[m * h + column].abs());
                    let mut moved = 0.0;
                    for choice in 0..k {
                        let e = routing.routes[m * k + choice] as usize;
                        let row = (e * h + column) * f;
                        let at = (m * k + choice) * f..(m * k + choice + 1) * f;
                        let (value, difference) = published(
                            Form::F32,
                            &expert[at.clone()],
                            &self.expert_down[row..row + f],
                            &expert_bound[at],
                        );
                        let score = f64::from(routing.scores[m * k + choice].abs());
                        magnitude += score * f64::from(value.abs());
                        moved += score * difference;
                    }
                    let (value, difference) = published(
                        Form::F32,
                        &shared[m * s..(m + 1) * s],
                        &self.shared_down[column * s..(column + 1) * s],
                        &shared_bound[m * s..(m + 1) * s],
                    );
                    let coefficient = f64::from(routing.coefficient[m].abs());
                    magnitude += coefficient * f64::from(value.abs());
                    moved += coefficient * difference;
                    (1.0 + gamma) * moved + 2.0 * gamma * magnitude
                })
                .collect::<Vec<_>>()
        })
        .concat()
    }
}

/// `value` published in `output`: rounded to BF16, or held in F32.
fn publish(output: Float, value: f32) -> f32 {
    match output {
        Float::Bf16 => bf16_round(value),
        Float::F32 => value,
        Float::F16 => panic!("the routed host model publishes BF16 or F32"),
    }
}
/// The expert weights of a `PackedBlock`.
#[derive(Clone, Copy, Debug)]
enum Experts {
    /// The 35B-A3B mix: gate/up q4k, down q5k.
    Packed,
    /// IQ4_XS weights, resident as iq4xs.
    Iq4,
    /// IQ4_NL weights, resident as iq4g32s, at a width not a multiple of 256
    /// (a 640-wide expert down).
    Iq4Blocks,
    /// Dense bf16 (GGUF F32/F16/BF16 experts are resident bf16).
    Bf16,
    /// Gemma / Nemotron formats: gate q4g32s (Q4_0), up mxfp4g32, down q5g32
    /// (Q5_1).
    Coded,
    /// Gate and up nvfp4g16, down q5g32s (Q5_0).
    Fp4,
    /// Fp4 calibrated for FP4 activations: gate and up nvfp4g16a4.
    Fp4A4,
    Fp4A4F,
    Mxfp8,
    /// Vector codes: gate and down iq2xs (IQ2_XS), up iq3xxs (IQ3_XXS).
    Grid,
    /// Nemotron 3.5 Bolt's vector codes: every expert and shared weight
    /// iq2xxs (IQ2_XXS).
    Iq2Xxs,
    /// A Q2_K quant's experts: gate and up q2k, whose two runs a block each
    /// fold a min term, down q3k.
    Q2,
}

/// The 35B-A3B storage mix at reduced width: expert weights per `Experts`,
/// shared q8.
struct PackedBlock {
    routed: Routed,
    expert_gate: seismic::Tensor,
    expert_up: seismic::Tensor,
    expert_down: seismic::Tensor,
    shared_gate: seismic::Tensor,
    shared_up: seismic::Tensor,
    shared_down: seismic::Tensor,
}

impl PackedBlock {
    const HIDDEN: usize = 512;

    const EXPERTS: usize = 16;
    const CHOICES: usize = 4;
    const SHARED: usize = 256;

    /// Expert features: Qwen3.8 Flash Next Q2's 640 (not a multiple of 256)
    /// for IQ4_NL single-block experts, else 256.
    fn features(experts: Experts) -> usize {
        match experts {
            Experts::Iq4Blocks => 640,
            _ => 256,
        }
    }

    fn new(device: &seismic::Device, experts: Experts) -> Self {
        let features = Self::features(experts);
        let (h, e, f, s) = (
            Self::HIDDEN as u64,
            Self::EXPERTS as u64,
            features as u64,
            Self::SHARED as u64,
        );
        // The representations of gate, up and down.
        let representations = match experts {
            Experts::Packed => ["q4k", "q4k", "q5k"],
            Experts::Iq4 => ["iq4xs"; 3],
            Experts::Iq4Blocks => ["iq4g32s"; 3],
            Experts::Bf16 => ["bf16"; 3],
            Experts::Coded => ["q4g32s", "mxfp4g32", "q5g32"],
            Experts::Fp4 => ["nvfp4g16", "nvfp4g16", "q5g32s"],
            Experts::Fp4A4F => ["nvfp4g16a4f", "nvfp4g16a4f", "q5g32s"],
            Experts::Mxfp8 => ["mxfp8g32a8", "mxfp8g32a8", "q5g32s"],
            Experts::Fp4A4 => ["nvfp4g16a4", "nvfp4g16a4", "q5g32s"],
            Experts::Grid => ["iq2xs", "iq3xxs", "iq2xs"],
            Experts::Iq2Xxs => ["iq2xxs"; 3],
            Experts::Q2 => ["q2k", "q2k", "q3k"],
        };
        let expert_weight = |which: usize, shape: &[u64], seed: u32| match experts {
            Experts::Bf16 => bf16_weight(device, shape, seed),
            _ => packed_weight(device, representations[which], shape, seed),
        };
        let (expert_gate, gate) = expert_weight(0, &[e, f, h], 41);
        let (expert_up, up) = expert_weight(1, &[e, f, h], 42);
        let (expert_down, down) = expert_weight(2, &[e, h, f], 43);
        let shared = match experts {
            Experts::Iq2Xxs => "iq2xxs",
            _ => "q8g32s",
        };
        let (shared_gate, sgate) = packed_weight(device, shared, &[s, h], 44);
        let (shared_up, sup) = packed_weight(device, shared, &[s, h], 45);
        let (shared_down, sdown) = packed_weight(device, shared, &[h, s], 46);
        Self {
            routed: Routed {
                hidden: Self::HIDDEN,
                choices: Self::CHOICES,
                features,
                shared: Self::SHARED,
                expert_gate: gate,
                expert_up: up,
                expert_down: down,
                shared_gate: sgate,
                shared_up: sup,
                shared_down: sdown,
                gate_scale: Vec::new(),
                up_scale: Vec::new(),
                recipes: Recipes::of([
                    representations[0],
                    representations[1],
                    representations[2],
                    shared,
                    shared,
                    shared,
                ]),
            },
            expert_gate,
            expert_up,
            expert_down,
            shared_gate,
            shared_up,
            shared_down,
        }
    }

    /// The same block with per-expert gate and up global scales, distinct
    /// per expert and between gate and up.
    fn scaled(mut self) -> Self {
        self.routed.gate_scale = expert_scales(Self::EXPERTS);
        self.routed.up_scale = self.routed.gate_scale.iter().rev().copied().collect();
        self
    }

    /// Synthetic routing of `rows` rows: distinct experts per row, skewed so
    /// some experts fill several tiles.
    fn routing(rows: usize, seed: u32) -> Routing {
        let (h, e, k) = (Self::HIDDEN, Self::EXPERTS, Self::CHOICES);
        let noise = pattern(rows * k * 3, seed, 1.0);
        let mut routes = Vec::with_capacity(rows * k);
        for row in 0..rows {
            let mut chosen = Vec::new();
            let mut index = row * k * 3;
            while chosen.len() < k {
                let pick = ((noise[index % noise.len()] + 1.0) * 0.5 * e as f32) as i32;
                let pick = if row % 2 == 0 { pick % 6 } else { pick }.min(e as i32 - 1);
                if !chosen.contains(&pick) {
                    chosen.push(pick);
                }
                index += 1;
                if index > row * k * 3 + 64 {
                    let next = (0..e as i32)
                        .find(|candidate| !chosen.contains(candidate))
                        .unwrap();
                    chosen.push(next);
                }
            }
            routes.extend(chosen);
        }
        let scores = pattern(rows * k, seed + 1, 1.0)
            .into_iter()
            .map(|v| 0.1 + 0.2 * (v + 1.0))
            .collect();
        Routing {
            rows,
            residual: pattern(rows * h, seed + 2, 2.0),
            normalized: pattern(rows * h, seed + 3, 2.0)
                .into_iter()
                .map(bf16_round)
                .collect(),
            routes,
            scores,
            coefficient: pattern(rows, seed + 4, 1.0)
                .into_iter()
                .map(|v| 0.5 + 0.4 * v)
                .collect(),
        }
    }
}

impl PackedBlock {
    fn check(&self, device: &Device, rows: usize, tile: usize) {
        let r = &self.routed;
        let label = |stage: &str| format!(
            "{stage} rows={rows} tile={tile} gate={} up={} down={}",
            self.expert_gate.element().representation(),
            self.expert_up.element().representation(),
            self.expert_down.element().representation(),
        );
        let routing = Self::routing(rows, 61);
        let (m, h, e, k, f, s) = (
            rows as u64,
            r.hidden as u64,
            Self::EXPERTS as u64,
            r.choices as u64,
            r.features as u64,
            r.shared as u64,
        );
        let a = Element::bf16();
        let (egw, euw, edw) = (
            self.expert_gate.element(),
            self.expert_up.element(),
            self.expert_down.element(),
        );
        let (sgw, suw, sdw) = (
            self.shared_gate.element(),
            self.shared_up.element(),
            self.shared_down.element(),
        );
        let scale = |v: &[f32]| (!v.is_empty()).then(|| f32_tensor(device, &[e], v));
        let gate_scale = scale(&r.gate_scale);
        let up_scale = scale(&r.up_scale);
        let has_gate_scale = gate_scale.is_some();
        let has_up_scale = up_scale.is_some();
        let normalized = bf16_tensor(device, &[m, h], &routing.normalized);
        let ids = routing.routes.iter().map(|&e| e as u32).collect::<Vec<_>>();
        let routes = u32_tensor(device, &[m, k], &ids);
        let sources = i32_tensor(device, &[m, k], &routing.routes);
        let scores = f32_tensor(device, &[m, k], &routing.scores);
        let coefficient = f32_tensor(device, &[m], &routing.coefficient);
        let residual = f32_tensor(device, &[m, 1, h], &routing.residual);
        let empty = |shape: &[u64]| {
            bf16_tensor(
                device,
                shape,
                &vec![f32::NAN; shape.iter().product::<u64>() as usize],
            )
        };
        let mut expert_product = empty(&[m, k, f]);
        let mut shared_product = empty(&[m, s]);
        device
            .prepare_kernel::<routed_expand::Entry>(&routed_expand::Spec {
                a,
                egw,
                euw,
                sgw,
                suw,
                has_gate_scale,
                has_up_scale,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_in_place(&routed_expand::Args {
                normalized: &normalized,
                routes: CertifiedTensor::host(&routes),
                expert_gate: &self.expert_gate,
                expert_up: &self.expert_up,
                shared_gate: &self.shared_gate,
                shared_up: &self.shared_up,
                gate_scale: gate_scale.as_ref(),
                up_scale: up_scale.as_ref(),
                expert_product: &mut expert_product,
                shared_product: &mut shared_product,
            })
            .unwrap();
        let (expert, shared) = r.expand(&routing, bf16_round);
        let (expert_err, shared_err) = r.expand_bounds(&routing, Float::Bf16, device.backend());
        let observed_expert = read_bf16(&expert_product);
        let observed_shared = read_bf16(&shared_product);
        bound::assert_within(&label("expert product"), &observed_expert, &expert, &expert_err);
        bound::assert_within(&label("shared product"), &observed_shared, &shared, &shared_err);
        let mut out = poison(device, &[m, 1, h]);
        device
            .prepare_kernel::<routed_output::Entry>(&routed_output::Spec {
                a,
                edw,
                sdw,
                has_inject: false,
                has_tier_down: false,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_with_dims(
                &routed_output::Args {
                    residual: &residual,
                    inject: None,
                    expert_product: &expert_product,
                    shared_product: &shared_product,
                    sources: CertifiedTensor::host(&sources),
                    scores: &scores,
                    coefficient: &coefficient,
                    expert_down: &self.expert_down,
                    tier_down: None,
                    shared_down: &self.shared_down,
                    out: &mut out,
                },
                &Default::default(),
                &[("TR", 0)],
            )
            .unwrap();
        // First isolate the down projection over the actual published products.
        let down = r.output(&routing, &observed_expert, &observed_shared, bf16_round);
        let down_err = r.output_bounds(
            &routing,
            (&observed_expert, &observed_shared),
            (&vec![0.; expert.len()], &vec![0.; shared.len()]),
            Float::Bf16,
        );
        let decode = read_f32(&out);
        bound::assert_within(&label("decode down"), &decode, &down, &down_err);
        let expected = r.output(&routing, &expert, &shared, bf16_round);
        let err = r.output_bounds(
            &routing,
            (&expert, &shared),
            (&expert_err, &shared_err),
            Float::Bf16,
        );
        bound::assert_within(&label("decode block"), &decode, &expected, &err);

        let b = group_blocks(m * k, e.min(m * k), tile as u64) + 1;
        let grouped::Tables {
            mut order,
            inverse,
            blocks,
            used,
            ..
        } = grouped::run(
            device,
            &routing.routes,
            r.choices,
            e as usize,
            tile,
            b as usize,
            0..rows,
        )
        .unwrap();
        // Make stale tail rows look live. Only the published block count
        // prevents them from overwriting the NaN canaries.
        let end = used as usize * tile;
        order[end..].fill(0);
        let used = u32_tensor(device, &[1], &[used]);
        let blocks = u32_tensor(device, &[b], &blocks);
        let row_order = i32_tensor(device, &[b, tile as u64], &order);
        let inverse = i32_tensor(device, &[m, k], &inverse);
        let placement = (0..e as i32)
            .map(|i| if i % 2 == 0 { i } else { -2 - i })
            .collect::<Vec<_>>();
        let placement = i32_tensor(device, &[e], &placement);
        let mut grouped = empty(&[b, tile as u64, h]);
        device
            .prepare_kernel::<routed_experts::Entry>(&routed_experts::Spec {
                act: routed_experts::GluActivation::Silu,
                glu_limit: None,
                gate_cap: None,
                up_cap: None,
                a,
                egw,
                euw,
                edw,
                has_records_gate: true,
                has_records_up: true,
                has_records_down: true,
                has_gate_scale,
                has_up_scale,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_in_place(&routed_experts::Args {
                normalized: &normalized,
                order: CertifiedTensor::host(&row_order),
                blocks: CertifiedTensor::host(&blocks),
                used: &used,
                placement: CertifiedTensor::host(&placement),
                expert_gate: &self.expert_gate,
                expert_up: &self.expert_up,
                expert_down: &self.expert_down,
                records_gate: Some(&self.expert_gate),
                records_up: Some(&self.expert_up),
                records_down: Some(&self.expert_down),
                gate_scale: gate_scale.as_ref(),
                up_scale: up_scale.as_ref(),
                out: &mut grouped,
            })
            .unwrap();
        for (i, (row, values)) in order
            .iter()
            .zip(read_bf16(&grouped).chunks_exact(r.hidden))
            .enumerate()
        {
            if i >= end || *row < 0 {
                assert!(values.iter().all(|v| v.is_nan()), "padding overwritten");
            } else {
                assert!(values.iter().all(|v| v.is_finite()), "choice was never published");
            }
        }
        let mut combined = poison(device, &[m, 1, h]);
        device
            .prepare_kernel::<routed_combine::Entry>(&routed_combine::Spec {
                a,
                sgw,
                suw,
                sdw,
                has_inject: false,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_in_place(&routed_combine::Args {
                residual: &residual,
                inject: None,
                expert_output: &grouped,
                inverse: CertifiedTensor::host(&inverse),
                used: &used,
                scores: &scores,
                normalized: &normalized,
                coefficient: &coefficient,
                shared_gate: &self.shared_gate,
                shared_up: &self.shared_up,
                shared_down: &self.shared_down,
                out: &mut combined,
            })
            .unwrap();
        bound::assert_within(&label("grouped prefill"), &read_f32(&combined), &expected, &err);
    }
}

fn check_formats(formats: &[Experts]) {
    for device in seismic_native_tests::every_device() {
        for &format in formats {
            let block = PackedBlock::new(&device, format);
            block.check(&device, 1, 4);
            let scaled = block.scaled();
            scaled.check(&device, 8, 8);
            if matches!(format, Experts::Packed) {
                for m in [10, 16] {
                    scaled.check(&device, m, 16);
                }
            }
        }
    }
}

#[test]
fn calibrated_decode_and_grouped_prefill_match_independent_packet_reference() {
    check_formats(&[Experts::Fp4A4, Experts::Fp4A4F, Experts::Mxfp8]);
}

#[test]
fn packed_decode_and_grouped_prefill_match_independent_packet_reference() {
    check_formats(&[
        Experts::Packed,
        Experts::Iq4,
        Experts::Iq4Blocks,
        Experts::Bf16,
        Experts::Coded,
        Experts::Fp4,
        Experts::Grid,
        Experts::Iq2Xxs,
        Experts::Q2,
    ]);
}
