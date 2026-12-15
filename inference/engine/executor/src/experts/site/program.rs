//! Bind one Seismic image for each distinct worker shape before issuing a request.
//! The pool owns admission and scheduling. A worker owns its launch scratch even
//! when it steals a share of another worker's stage.

use super::*;
use magnitude_kernels::entries::{
    block_fwht_256, routed_site_accumulate as accumulate, routed_site_activate as activate,
    routed_site_inv_rms as inverse, routed_site_join as join, routed_site_project as project,
    routed_site_squares as squares,
};
use seismic::kernel::{CpuWorkerArg as Arg, CpuWorkerPlan as Plan, KernelEntry};
use seismic::{Device, Element};
use std::ops::Range;

const BATCH: usize = 4;

struct Compiler<'a> {
    device: &'a Device,
    scratch: usize,
}

impl Compiler<'_> {
    fn form<E: KernelEntry>(
        &mut self,
        spec: E::Spec,
        dims: &[(&'static str, u64)],
    ) -> Result<Plan, String> {
        let plan = self
            .device
            .prepare_cpu_worker::<E>(&spec, dims)
            .map_err(|e| format!("CPU site {} {dims:?}: {e}", E::NAME))?;
        self.scratch = self.scratch.max(plan.scratch_bytes());
        Ok(plan)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Form {
    gate: Option<Element>,
    up: Element,
    down: Element,
    shape: SiteShape,
}

impl Form {
    fn of(layer: &SiteLayer) -> Self {
        let tensors = layer.tensors.read().expect("site tensors");
        let mut shape = layer.shape;
        // Only the presence of rotation specializes the program.
        shape.input_basis = shape.input_basis.map(|_| (0, 0));
        Self {
            gate: tensors.gate.as_ref().map(|r| r.element),
            up: tensors.up.element,
            down: tensors.down.element,
            shape,
        }
    }
}

pub(super) fn prepare(layers: &[SiteLayer], workers: usize) -> Result<Vec<Arc<Programs>>, String> {
    let Some(first) = layers.first() else {
        return Ok(vec![]);
    };
    let mut forms: Vec<(Form, Arc<Programs>)> = Vec::new();
    layers
        .iter()
        .map(|layer| {
            let key = Form::of(layer);
            if let Some((_, program)) = forms.iter().find(|(form, _)| form == &key) {
                return Ok(program.clone());
            }
            let plan = Arc::new(Programs::new(&first.device, key, workers)?);
            forms.push((key, plan.clone()));
            Ok(plan)
        })
        .collect()
}

struct Projection {
    k: usize,
    rows: usize,
    panel: usize,
    panel_bytes: usize,
    // Active rows, stored rows and active contraction width.
    plans: BTreeMap<(usize, usize, usize), (Plan, u64)>,
}

impl Projection {
    fn new(
        c: &mut Compiler<'_>,
        w: Element,
        rows: usize,
        k: usize,
        widths: &BTreeSet<usize>,
        max_rows: usize,
    ) -> Result<Self, String> {
        let panel = TILE.max(w.tile_rows() as usize);
        let bytes = |n: usize| {
            w.canonical_byte_len(&[n as u64, k as u64])
                .map_err(|e| e.to_string())
        };
        let panel_bytes =
            usize::try_from(bytes(panel)?).map_err(|_| "CPU site panel exceeds host")?;
        let mut plans = BTreeMap::new();
        for m in 1..=BATCH.min(max_rows) {
            for t in [panel, rows % panel]
                .into_iter()
                .filter(|&t| t > 0 && t <= rows)
            {
                for &count in widths {
                    let spec = project::Spec {
                        w,
                        precision: Default::default(),
                    };
                    let dims = &[
                        ("M", m as u64),
                        ("T", t as u64),
                        ("K", k as u64),
                        ("C", count as u64),
                    ];
                    let plan = if w.cpu_int8() {
                        // The site's admission evaluates this same quantized option.
                        let plan = c
                            .device
                            .prepare_cpu_worker_with_quantized_activation::<project::Entry>(
                                &spec, dims,
                            )
                            .map_err(|e| format!("CPU site packed projection {dims:?}: {e}"))?;
                        c.scratch = c.scratch.max(plan.scratch_bytes());
                        plan
                    } else {
                        c.form::<project::Entry>(spec, dims)?
                    };
                    plans.insert((m, t, count), (plan, bytes(t)?));
                }
            }
        }
        Ok(Self {
            k,
            rows,
            panel,
            panel_bytes,
            plans,
        })
    }

    fn run(
        &self,
        scratch: &mut [u8],
        record: &HeldWeights,
        first: usize,
        columns: Range<usize>,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let count = columns.len();
        let rows = x.len() / count;
        let width = out.len() / rows;
        assert_eq!(rows * count, x.len());
        assert_eq!(rows * width, out.len());
        assert!(
            first + width <= self.rows
                && columns.end <= self.k
                && columns.start % quant::Q8_BLOCK == 0
        );
        let k_block = u32::try_from(columns.start / quant::Q8_BLOCK).expect("K block fits Index");
        let mut tmp = [0.0; BATCH * 32];
        let mut row = 0;
        while row < rows {
            let m = (rows - row).min(BATCH);
            let input = &x[row * count..(row + m) * count];
            for p in first / self.panel..(first + width).div_ceil(self.panel) {
                let base = p * self.panel;
                let t = self.panel.min(self.rows - base);
                let (plan, bytes) = &self.plans[&(m, t, count)];
                // SAFETY: issue holds this entire immutable tier record through
                // retirement. Panels start on complete physical tile boundaries.
                let w = unsafe { record.as_slice_at(p * self.panel_bytes, *bytes) };
                launch(
                    plan,
                    scratch,
                    &mut [
                        Arg::F32(input),
                        Arg::Bytes(w),
                        Arg::U32(k_block),
                        Arg::F32Mut(&mut tmp[..m * t]),
                    ],
                )?;
                let start = base.max(first);
                let end = (base + t).min(first + width);
                for r in 0..m {
                    let dst = (row + r) * width + (start - first);
                    let src = r * t + (start - base);
                    out[dst..dst + (end - start)].copy_from_slice(&tmp[src..src + (end - start)]);
                }
            }
            row += m;
        }
        Ok(())
    }
}

fn launch(plan: &Plan, scratch: &mut [u8], args: &mut [Arg<'_>]) -> Result<(), String> {
    plan.run(scratch, args).map_err(|e| e.to_string())
}

pub(super) struct Programs {
    pub(super) scratch: usize,
    gate: Option<Projection>,
    up: Projection,
    down: Projection,
    activation: BTreeMap<usize, Plan>,
    join: BTreeMap<usize, Plan>,
    squares: BTreeMap<usize, Plan>,
    inverse: Option<Plan>,
    accumulate: BTreeMap<usize, Plan>,
    rotation: Option<Plan>,
}

pub(super) fn projection_widths(shape: SiteShape, workers: usize) -> BTreeSet<usize> {
    let (h, f) = (shape.hidden, shape.features);
    let mut widths = BTreeSet::from([h]);
    if split_k(shape, 1, workers) {
        // Record rotation permutes worker IDs. Each share has at most
        // two partial ends and every other contraction spans the whole K.
        let groups = quant::blocks(h);
        for worker in 0..workers {
            let units = share(worker, workers, f.div_ceil(TILE) * groups);
            if !units.is_empty() {
                for tile in [units.start / groups, (units.end - 1) / groups] {
                    widths.insert(columns(&units, tile, h).len());
                }
            }
        }
    }
    widths
}

impl Programs {
    fn new(device: &Device, form: Form, workers: usize) -> Result<Self, String> {
        let mut c = Compiler { device, scratch: 0 };
        let shape = form.shape;
        let (h, f) = (shape.hidden, shape.features);
        let widths = projection_widths(shape, workers);
        let max_rows = shape.rows * shape.choices;
        let up = Projection::new(&mut c, form.up, f, h, &widths, max_rows)?;
        let gate = form
            .gate
            .filter(|&e| e != form.up)
            .map(|e| Projection::new(&mut c, e, f, h, &widths, max_rows))
            .transpose()?;
        let down = Projection::new(&mut c, form.down, h, f, &BTreeSet::from([f]), max_rows)?;
        let mut activation = BTreeMap::new();
        let mut join = BTreeMap::new();
        let mut squares = BTreeMap::new();
        let mut accumulate = BTreeMap::new();
        let (glu_limit, gate_cap, up_cap) = crate::operators::compiled::glu_limits(shape.limit);
        let act = match shape.function {
            ActivationFunction::Silu => activate::UpActivation::Silu,
            ActivationFunction::GeluTanh => activate::UpActivation::Gelu,
            ActivationFunction::ReluSquared => activate::UpActivation::Relu2,
        };
        for n in [TILE, f % TILE].into_iter().filter(|&n| n > 0 && n <= f) {
            let dims = &[("N", n as u64)];
            activation.insert(
                n,
                c.form::<activate::Entry>(
                    activate::Spec {
                        act,
                        glu_limit,
                        gate_cap,
                        up_cap,
                        has_gate: form.gate.is_some(),
                        precision: Default::default(),
                    },
                    dims,
                )?,
            );
            if widths.len() > 1 {
                join.insert(
                    n,
                    c.form::<join::Entry>(
                        join::Spec {
                            precision: Default::default(),
                        },
                        dims,
                    )?,
                );
            }
        }
        let norm = shape.expert_output_norm.is_some();
        let channels = (0..workers)
            .map(|w| channel_range(w, workers, h).len())
            .collect::<BTreeSet<_>>();
        for n in channels.into_iter().filter(|&n| n != 0) {
            let dims = &[("N", n as u64)];
            if norm {
                squares.insert(
                    n,
                    c.form::<squares::Entry>(
                        squares::Spec {
                            precision: Default::default(),
                        },
                        dims,
                    )?,
                );
            }
            accumulate.insert(
                n,
                c.form::<accumulate::Entry>(
                    accumulate::Spec {
                        has_norm: norm,
                        precision: Default::default(),
                    },
                    dims,
                )?,
            );
        }
        let inverse = norm
            .then(|| {
                c.form::<inverse::Entry>(
                    inverse::Spec {
                        precision: Default::default(),
                    },
                    &[("W", workers as u64)],
                )
            })
            .transpose()?;
        let rotation = shape
            .input_basis
            .map(|_| {
                c.form::<block_fwht_256::Entry>(
                    block_fwht_256::Spec {
                        a: Element::f32(),
                        precision: Default::default(),
                    },
                    &[("R", 1), ("W", rht::BLOCK_SIZE as u64)],
                )
            })
            .transpose()?;
        Ok(Self {
            gate,
            up,
            down,
            activation,
            join,
            squares,
            inverse,
            rotation,
            accumulate,
            scratch: c.scratch,
        })
    }

    pub(super) fn worker<'a>(&'a self, scratch: &'a mut [u8]) -> Worker<'a> {
        Worker { p: self, scratch }
    }
}

pub(super) struct Worker<'a> {
    p: &'a Programs,
    scratch: &'a mut [u8],
}

impl Worker<'_> {
    pub(super) fn rotate(
        &mut self,
        input: &[f32],
        seed: u64,
        layer: u32,
        role: rht::Role,
        block: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        launch(
            self.p.rotation.as_ref().unwrap(),
            self.scratch,
            &mut [
                Arg::F32(input),
                Arg::U64(seed),
                Arg::U32(layer),
                Arg::U32(role as u32),
                Arg::U32(block as u32),
                Arg::F32Mut(out),
            ],
        )
    }

    pub(super) fn expand(
        &mut self,
        expert: &Expert,
        first: usize,
        columns: Range<usize>,
        x: &[f32],
        gate: &mut [f32],
        up: &mut [f32],
    ) -> Result<(), String> {
        if let Some(record) = &expert.gate {
            self.p.gate.as_ref().unwrap_or(&self.p.up).run(
                self.scratch,
                record,
                first,
                columns.clone(),
                x,
                gate,
            )?;
        }
        self.p
            .up
            .run(self.scratch, &expert.up, first, columns, x, up)
    }

    pub(super) fn activate(
        &mut self,
        expert: &Expert,
        gate: &[f32],
        up: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let (gs, us) = expert.scales;
        let plan = &self.p.activation[&out.len()];
        if expert.gate.is_some() {
            launch(
                plan,
                self.scratch,
                &mut [
                    Arg::F32(gate),
                    Arg::F32(up),
                    Arg::F32Scalar(gs),
                    Arg::F32Scalar(us),
                    Arg::F32Mut(out),
                ],
            )
        } else {
            launch(
                plan,
                self.scratch,
                &mut [
                    Arg::F32(up),
                    Arg::F32Scalar(gs),
                    Arg::F32Scalar(us),
                    Arg::F32Mut(out),
                ],
            )
        }
    }

    pub(super) fn join(&mut self, partial: &[f32], sum: &mut [f32]) -> Result<(), String> {
        launch(
            &self.p.join[&sum.len()],
            self.scratch,
            &mut [Arg::F32(partial), Arg::F32Mut(sum)],
        )
    }

    pub(super) fn down(
        &mut self,
        expert: &Expert,
        first: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        self.p
            .down
            .run(self.scratch, &expert.down, first, 0..self.p.down.k, x, out)
    }

    pub(super) fn squares(&mut self, dots: &[f32], out: &mut f32) -> Result<(), String> {
        launch(
            &self.p.squares[&dots.len()],
            self.scratch,
            &mut [Arg::F32(dots), Arg::F32Mut(std::slice::from_mut(out))],
        )
    }

    pub(super) fn inverse(
        &mut self,
        sums: &[f32],
        inv_h: f32,
        eps: f32,
        out: &mut f32,
    ) -> Result<(), String> {
        launch(
            self.p.inverse.as_ref().unwrap(),
            self.scratch,
            &mut [
                Arg::F32(sums),
                Arg::F32Scalar(inv_h),
                Arg::F32Scalar(eps),
                Arg::F32Mut(std::slice::from_mut(out)),
            ],
        )
    }

    pub(super) fn accumulate(
        &mut self,
        dots: &[f32],
        weight: f32,
        norm: Option<&[f32]>,
        inv: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let plan = &self.p.accumulate[&dots.len()];
        if let Some(norm) = norm {
            launch(
                plan,
                self.scratch,
                &mut [
                    Arg::F32(dots),
                    Arg::F32Scalar(weight),
                    Arg::F32(norm),
                    Arg::F32Scalar(inv),
                    Arg::F32Mut(out),
                ],
            )
        } else {
            launch(
                plan,
                self.scratch,
                &mut [
                    Arg::F32(dots),
                    Arg::F32Scalar(weight),
                    Arg::F32Scalar(inv),
                    Arg::F32Mut(out),
                ],
            )
        }
    }
}
