//! Exercise each actual staged specialization at one cell. The reference
//! uses exact integers, with zero matrix products so routing, optional ports,
//! clamps, register rows and reductions are independently observable.

use super::*;

impl Projection<'_> {
    fn fixture_inputs<'a, K>(
        &'a self,
        class: &'a Class<K>,
        op: &'a Invocation<K>,
    ) -> impl Iterator<Item = (&'static str, Element, &'a [u64])> {
        op.args.0.iter().filter_map(move |(name, arg)| {
            let Arg::Tensor(src, shape) = arg else {
                return None;
            };
            let element = match *src {
                Source::Result(i) | Source::PatchRows(i) => class.ops[i].element,
                Source::Weight(role) => self.weights[&role].resident,
                Source::Input(i) => i.element(),
                Source::Constant(Constant::Identity(_)) => Element::u32(),
                Source::Constant(Constant::Filled(..)) => Element::f32(),
            };
            Some((*name, element, shape.as_slice()))
        })
    }
}

/// Each fixture holds exactly one destination alongside every bound tensor.
/// The same weight in two ports is allocated twice by the fixture.
pub(crate) fn qualification_bytes(
    load: &ModelLoadPlan,
    ops: &crate::VisionProgramPlan,
    executor: &seismic::Executor,
) -> Result<u64, String> {
    let projection = Projection {
        ops: ops.clone(),
        weights: Projection::weights(load),
    };
    let class = projection.class(ops.cell_rows, &mut HashSet::new())?;
    let mut peak = 0;
    for op in &class.ops {
        let mut allocations = Vec::with_capacity(op.args.0.len() + 1);
        for (_, element, shape) in projection.fixture_inputs(&class, op) {
            allocations.push(element.canonical_byte_len(shape).map_err(diagnostic)?);
        }
        allocations.push(
            op.element
                .canonical_byte_len(&op.shape)
                .map_err(diagnostic)?,
        );
        peak = peak.max(crate::device_claim_bytes_for_allocations(
            executor,
            allocations,
            None,
        )?);
    }
    Ok(peak)
}

pub(crate) fn qualify_vision(
    charges: &seismic::Charges,
    load: &ModelLoadPlan,
    description: &VisionDescription,
    precision: &PrecisionContract,
) -> Result<Vec<(KernelSpecialization, [u8; 32])>, String> {
    let projection = Projection::new(description, load)?;
    let mut catalog = TargetCatalog::new(charges.device()).map_err(diagnostic)?;
    catalog.set_precision(precision.clone());
    let class = projection.class(projection.ops.cell_rows, &mut catalog)?;
    let mut seen = HashSet::new();
    let mut probes = Vec::new();
    for (source, op) in projection.ops.ops.iter().zip(&class.ops) {
        let fixture = Fixture::of(&source.operands);
        let mut bound = Vec::new();
        for (name, element, shape) in projection.fixture_inputs(&class, op) {
            bound.push(fixture.argument(charges, name, element, shape)?);
        }
        let output = Tensor::zeros(charges, op.element, &op.shape).map_err(diagnostic)?;
        let args = op.encode(&bound, &output);
        let selected = op.kernel.select(&args)
            .map_err(|e| format!("{:?} fixture binding failed: {e:?}", source.kernel.entry))?;
        let observation = op.kernel
            .observation(&charges.device(), &selected, &args, op.args.regime())
            .map_err(diagnostic)?;
        if !seen.insert((observation.clone(), source.kernel.clone())) {
            continue;
        }
        seismic::step::enqueue(&charges.device(), &selected, args)
            .and_then(|pending| pending.wait())
            .map_err(|e| format!("{:?} fixture dispatch failed: {e:?}", source.kernel.entry))?;
        let data = output.read_to_host().map_err(diagnostic)?;
        let actual = op
            .element
            .decode_host(&op.shape, &data)
            .ok_or("invalid vision fixture result")?;
        if let Some((i, x)) = actual
            .iter()
            .enumerate()
            .find(|(_, x)| **x != f64::from(fixture.expected))
        {
            return Err(format!(
                "{:?} at {i} returned {x}, expected {}",
                source.kernel.entry, fixture.expected
            ));
        }
        probes.push(observation);
    }
    Ok(probes)
}

struct Fixture {
    fill: Vec<(&'static str, f32)>,
    expected: f32,
}

impl Fixture {
    fn of(op: &VisionOperands) -> Self {
        use VisionOperands::*;
        let (fill, expected) = match op {
            PatchStem { bias, table, .. } => (
                vec![("bias", 1.), ("table", 2.), ("coefficients", 0.25)],
                if bias.is_some() { 1. } else { 0. } + if table.is_some() { 2. } else { 0. },
            ),
            Norm {
                kind, activation, ..
            } => match (kind, activation) {
                (VisionNormKind::Layer { .. }, None) => (vec![("bias", 2.)], 2.),
                (VisionNormKind::Identity, None) => (vec![("source", 3.)], 3.),
                _ => (vec![], 0.),
            },
            Linear { tail, bias, .. } => {
                let b = if bias.is_some() && !matches!(tail, LinearTail::Activated(_)) {
                    2.
                } else {
                    0.
                };
                let value = match tail {
                    LinearTail::Gate(_) => b * 2.,
                    LinearTail::Residual(_) => b + 3.,
                    _ => b,
                };
                (
                    vec![
                        ("bias", b),
                        ("clamp_min", -1.),
                        ("clamp_max", 2.),
                        ("residual", 3.),
                        ("gate", 2.),
                    ],
                    value,
                )
            }
            Clamp { .. } => (vec![("x", 4.), ("minimum", -2.), ("maximum", 2.)], 2.),
            Attention { value_norm, .. } => {
                if *value_norm {
                    (vec![("value_norm", 1.)], 0.)
                } else {
                    (vec![("value", 2.)], 2.)
                }
            }
            GatedConvolution { .. } => (vec![("value", 2.), ("gate", 2.), ("weight", 1.)], 4.),
            Pool { standard, .. } => (
                vec![("standard_bias", 2.), ("standard_scale", 3.)],
                if standard.is_some() { -6. } else { 0. },
            ),
            Position { .. } | Registers { .. } => (
                vec![("source", 1.), ("table", 2.), ("coefficients", 0.25)],
                3.,
            ),
            PostNormResidual { .. } => (vec![("residual", 2.), ("norm", 1.)], 2.),
            ResidualAdd { .. } => (vec![("residual", 2.), ("y", 3.)], 5.),
            Frame { .. } => (
                vec![("cells", 3.), ("start", 5.), ("row_end", 7.), ("end", 11.)],
                3.,
            ),
        };
        Self { fill, expected }
    }

    fn argument(
        &self,
        charges: &seismic::Charges,
        name: &str,
        element: Element,
        shape: &[u64],
    ) -> Result<Tensor, String> {
        let count = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
            .ok_or("fixture extent overflow")?;
        let data = match name {
            "spans" => (1u64 << 32).to_le_bytes().repeat(count),
            "neighbors" => (0..count)
                .flat_map(|i| {
                    if i % (shape[1] as usize) == 0 {
                        0u32
                    } else {
                        u32::MAX
                    }
                    .to_le_bytes()
                })
                .collect(),
            "order" | "out_rows" => (0..u32::try_from(count).map_err(diagnostic)?)
                .flat_map(u32::to_le_bytes)
                .collect(),
            "indices" => vec![0; count * 4],
            _ => {
                let Some(&(_, value)) = self.fill.iter().find(|(k, _)| *k == name) else {
                    return Tensor::zeros(charges, element, shape).map_err(diagnostic);
                };
                if element == Element::f32() {
                    value.to_le_bytes().repeat(count)
                } else if element == Element::f16() {
                    seismic::f16_bits(value).to_le_bytes().repeat(count)
                } else if element == Element::bf16() {
                    ((value.to_bits() >> 16) as u16).to_le_bytes().repeat(count)
                } else {
                    return Err(format!("invalid fixture port {name} of type {element:?}"));
                }
            }
        };
        let tensor = Tensor::from_host(charges, element, shape, &data).map_err(diagnostic)?;
        if element == Element::u32() || element == Element::u64() {
            record_host_tensor_shadow(&tensor, &data);
        }
        Ok(tensor)
    }
}
