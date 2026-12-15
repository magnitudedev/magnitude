//! A streamed layer's CPU site admission: the measurement job,
//! once per sited binding ([`crate::assessment::SiteRequest`]), has the host
//! compute executor (sized as a load's) answer a request of every decode
//! row's choices over the binding's representative records, and compares
//! its output with the reference, f32 math over the stored weights, at the
//! load's precision contract.
//! The site is never compared with a device's output. A load runs none of
//! it: it reads the verdict.

use super::{
    SiteLayer, SiteRecords, SiteScales, SiteShape, SiteTensors, activate, gated, wait_site_ready,
};
use crate::assessment::SiteRequest;
use crate::planning::RecordTensor;
use seismic::{
    DeclaredProvenance, Element, MeasuredErrorSummary, ObservableTarget, PrecisionContract, Tensor,
    rht,
};
use std::fmt;

/// Run `request`'s site in the measurement job, on its contained `device`:
/// the precision system's verdict, or why the pool failed to answer, which
/// says nothing of the arithmetic.
///
/// Every decode row names `K` choices, choice k of row m the representative
/// tier record `(m K + k) mod records` (and the expert of its index), with
/// representative weights and rows, and representative per-expert scales of
/// the gate (where gated) and the up, so the scaled arithmetic a layer with
/// second-level scales runs is what is admitted (an unscaled stack's is the
/// same arithmetic at a scale of one, which is exact); the site's output
/// `[VERIFY_ROWS, H]` is compared with the reference's.
pub(crate) fn admit_site(
    charges: &seismic::Charges,
    request: &SiteRequest,
) -> Result<Result<(), String>, String> {
    if !crate::operators::routed::supports_cpu_site(
        false,
        request.form.input_basis,
        request.form.expert_output_norm.is_some(),
        false,
    ) {
        return Ok(Err(
            "CPU site is unsupported for routed forms requiring device projection or output norm"
                .to_owned(),
        ));
    }
    let failed = |error: &dyn fmt::Display| error.to_string();
    let to = |value: u64| usize::try_from(value).map_err(|error| failed(&error));
    let shape = SiteShape::of(&request.form, request.form.input_basis.then_some((0, 0)))?;
    let (rows, choices, hidden, features) =
        (shape.rows, shape.choices, shape.hidden, shape.features);
    let records = (rows * choices).min(to(request.tier)?);
    if records == 0 {
        return Err(failed(&"a sited layer's bank has no host tier record"));
    }
    // The records the site reads, in the bank's resident form, each the
    // conversion of a representative stored record, with its values.
    let seed = std::cell::Cell::new(0);
    let held = request.form.record.try_map(|_, tensor| {
        seed.set(seed.get() + 1);
        held_records(charges, tensor, records as u64, seed.get())
    })?;
    let tensors = SiteTensors {
        gate: held.gate.as_ref().map(|held| held.records.clone()),
        up: held.up.records.clone(),
        down: held.down.records.clone(),
    };
    let shape = SiteShape {
        experts: records,
        ..shape
    };
    let scale = |seed| {
        pattern(records, seed, 0.5)
            .iter()
            .map(|scale| scale.abs() + 0.5)
            .collect::<std::sync::Arc<[f32]>>()
    };
    let output_norm = shape.expert_output_norm.map(|_| {
        pattern(records * hidden, 19, 0.5)
            .iter()
            .map(|w| w.abs() + 0.5)
            .collect::<std::sync::Arc<[f32]>>()
    });
    let scales = SiteScales {
        gate: held.gate.is_some().then(|| scale(13)),
        up: Some(scale(17)),
        output_norm,
    };
    // Normalize the qualification inputs so stage-1 pre-activations (`gate`,
    // `up`) have O(1) variance regardless of the synthetic `finite_source`
    // weight scale (whose RMS can be ~1000x larger than trained weights):
    // Q8 quantization is scale-equivariant, while `GluLimit` clamps at a
    // fixed physical threshold.
    let rms = |values: &[f32]| -> f64 {
        let mean_sq = values
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
            / values.len().max(1) as f64;
        mean_sq.sqrt()
    };
    let weight_rms = held.gate.as_ref().map_or_else(
        || rms(&held.up.values),
        |gate| rms(&held.up.values).max(rms(&gate.values)),
    );
    let input_scale = if weight_rms > 0.0 && weight_rms.is_finite() {
        ((3.0 / hidden as f64).sqrt() / weight_rms) as f32
    } else {
        1.0
    };
    let values = pattern(rows * hidden, 7, input_scale);
    let weights = pattern(rows * choices, 11, 0.5)
        .iter()
        .map(|weight| weight.abs() + 0.25)
        .collect::<Vec<_>>();
    let entries = (0..rows * choices)
        .map(|entry| {
            (
                entry / choices,
                entry % records,
                weights[entry],
                entry % records,
            )
        })
        .collect::<Vec<_>>();
    // The reference: f32 math over the stored values, each dot summed in
    // f64 and rounded once.
    let dot = |weights: &[f32], x: &[f32]| {
        weights
            .iter()
            .zip(x)
            .map(|(w, x)| f64::from(*w) * f64::from(*x))
            .sum::<f64>() as f32
    };
    let mut reference = vec![0.0f32; rows * hidden];
    let glu = gated(shape.function, shape.limit);
    let mut x_rot = vec![0.0f32; hidden];
    for &(row, record, weight, expert) in &entries {
        let x_raw = &values[row * hidden..(row + 1) * hidden];
        let x: &[f32] = if let Some((seed, layer)) = shape.input_basis {
            x_rot.copy_from_slice(x_raw);
            rht::transform_row_f32(&mut x_rot, seed, layer, rht::Role::Up, 0);
            &x_rot
        } else {
            x_raw
        };
        fn matrix(held: &Held, record: usize, row: usize, width: usize) -> &[f32] {
            &held.values[(record * held.records.rows + row) * width..][..width]
        }
        let scaled = |scales: &Option<std::sync::Arc<[f32]>>, sum: f32| {
            scales.as_ref().map_or(sum, |scales| scales[expert] * sum)
        };
        let mut product = (0..features)
            .map(|feature| {
                let up = scaled(
                    &scales.up,
                    dot(matrix(&held.up, record, feature, hidden), x),
                );
                match &held.gate {
                    Some(gate) => {
                        let gate =
                            scaled(&scales.gate, dot(matrix(gate, record, feature, hidden), x));
                        glu(gate, up)
                    }
                    None => activate(shape.function, up),
                }
            })
            .collect::<Vec<_>>();
        if let Some((seed, layer)) = shape.input_basis {
            rht::transform_row_f32(&mut product, seed, layer, rht::Role::Down, 0);
        }
        let mut down = (0..hidden)
            .map(|channel| dot(matrix(&held.down, record, channel, features), &product))
            .collect::<Vec<_>>();
        if let (Some(eps_bits), Some(norm_weights)) =
            (shape.expert_output_norm, &scales.output_norm)
        {
            let eps = f32::from_bits(eps_bits);
            let mean_sq = down
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / hidden as f64;
            let inv_rms = (mean_sq + f64::from(eps)).sqrt().recip();
            let norm_row = &norm_weights[expert * hidden..(expert + 1) * hidden];
            for (v, &n) in down.iter_mut().zip(norm_row) {
                *v = (f64::from(*v) * inv_rms * f64::from(n)) as f32;
            }
        }
        for channel in 0..hidden {
            reference[row * hidden + channel] += weight * down[channel];
        }
    }
    // Worker count changes reduction partitioning and the generated
    // contraction widths. Qualify every team the shared pool can open,
    // using one reference and one set of representative records.
    let device = charges.device();
    let machine = crate::experts::Machine::site_machine(device.topology(), device.info());
    let candidates = machine.candidates();
    if candidates.is_empty() {
        return Ok(Err("no memory-attached performance core serves the CPU site".into()));
    }
    for threads in candidates {
        let layer = SiteLayer::owned(charges, tensors.clone(), scales.clone(), shape)
            .map_err(|error| failed(&error))?;
        let compute = crate::experts::HostCompute::start(vec![layer], &threads)
            .map_err(|error| failed(&error))?;
        let handle = compute.handle();
        let _flight = handle.flight().expect("a site of one layer");
        let layer = &handle.layers()[0];

        let step = 1;
        let slot = shape.slot(step);
        layer.request(step, &entries, &values);
        if let Err(error) = wait_site_ready(
            || layer.ready(slot),
            step,
            || handle.is_stopped(),
            std::time::Duration::from_secs(30),
            || "CPU site admission".to_owned(),
        ) {
            let Some(failure) = handle.take_site_failure(step) else {
                return Err(error);
            };
            return Err(format!("{error}: {}", failure.reasons.join("; ")));
        }
        let output = layer.output(slot);

        // Only the projected matrices contribute weight noise. Per-expert
        // scales and normalization vectors are not additional matrix operands.
        let matrices = request
            .form
            .record
            .iter()
            .map(|(_, tensor)| tensor.source);
        if let Err(reason) = compare_output(
            &request.requirement,
            request.activation,
            matrices,
            &reference,
            &output,
        ) {
            return Ok(Err(format!("{} CPU workers: {reason}", threads.count())));
        }
    }
    Ok(Ok(()))
}

/// The CPU site publishes a single f32 tensor. Measure the reference's
/// activation cell widths and combine that noise in quadrature with the
/// sharpest contributing weight. The contract owns all thresholds.
fn compare_output(
    contract: &PrecisionContract,
    activation: Element,
    matrices: impl IntoIterator<Item = Element>,
    reference: &[f32],
    actual: &[f32],
) -> Result<(), String> {
    let target = ObservableTarget::result(0);
    let mut provenance = DeclaredProvenance::default();
    provenance.record_tensor_write(0, target.clone());
    if contract
        .required_observables(&provenance)
        .iter()
        .any(|other| *other != target)
    {
        return Err("CPU site contract requires evidence beyond its only output".into());
    }
    let dtype = activation
        .dtype()
        .ok_or_else(|| format!("invalid CPU site activation {}", activation.name()))?;
    // A converted layout must never grant itself a coarser noise budget.
    // External packet sources use their registered canonical packet codes.
    // One unresolved matrix leaves only the zero lower bound on the minimum.
    let weight_noise = matrices
        .into_iter()
        .map(|source| {
            source.relative_rounding_noise().or_else(|| {
                source.converted(seismic::Layout::Packet, seismic::OperandRecipe::Rounded)?
                    .relative_rounding_noise()
            })
        })
        .reduce(|a, b| Some(a?.min(b?)))
        .flatten();
    if let Some(noise) = weight_noise {
        provenance.set_weight_noise(target.clone(), seismic::Finite::new(noise)?);
    }
    let evidence = MeasuredErrorSummary::observe_f32(dtype, reference, actual)
        .map_err(|reason| format!("CPU site {reason}"))?;
    if !contract.satisfies_error(&target, &provenance, &evidence) {
        return Err(format!("CPU site missed {contract:?} with {evidence:?}, weight RMS {weight_noise:?}"));
    }
    Ok(())
}

/// `count` deterministic values in `[-scale, scale)` of seed `seed`.
fn pattern(count: usize, seed: u32, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|index| {
            ((index as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40_503))
                >> 8) as f32
                / (1u32 << 24) as f32
        })
        .map(|unit| (2.0 * unit - 1.0) * scale)
        .collect()
}

/// A routed tensor's representative records as the site reads them, and
/// their values `[records, N, K]`, as stored.
struct Held {
    records: SiteRecords,
    values: Vec<f32>,
}

/// `count` records of `tensor` in host-shared storage, in its resident
/// form, each the conversion of a representative stored record (seed
/// `seed`): a dense source's values in `[-1/2, 1/2)`, a packed source's
/// pseudo-random bytes in its domain with every value finite
/// (`Element::finite_source`), so the comparison is over numbers.
fn held_records(
    charges: &seismic::Charges,
    tensor: RecordTensor,
    count: u64,
    seed: u64,
) -> Result<Held, String> {
    let failed = |error: &dyn fmt::Display| error.to_string();
    let [n, k] = tensor.matrix;
    let record = [1, n, k];
    let stored_bytes = usize::try_from(tensor.stored_bytes().map_err(|error| failed(&error))?)
        .map_err(|error| failed(&error))?;
    let held =
        Tensor::shared(charges, tensor.resident, &[count, n, k]).map_err(|error| failed(&error))?;
    let placement = held
        .record_placement()
        .ok_or_else(|| failed(&"tier records the host does not place"))?;
    for index in 0..count {
        let seed = (seed * 131 + index) as u32;
        let stored = match tensor.source.dtype() {
            Some(dtype) if dtype.is_float() => {
                let values = pattern((n * k) as usize, seed, 0.5)
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();
                tensor.source.repack_host(Element::f32(), &record, &values)
            }
            _ => {
                let bytes = pattern(stored_bytes, seed, 1.0)
                    .iter()
                    .map(|value| (value * 127.0) as i8 as u8)
                    .collect();
                tensor.resident.finite_source(tensor.source, &record, bytes)
            }
        }
        .ok_or_else(|| {
            failed(&format!(
                "no representative {} record",
                tensor.source.name()
            ))
        })?;
        let resident = tensor
            .resident
            .repack_host(tensor.source, &record, &stored)
            .ok_or_else(|| failed(&"the stored record has no conversion into its resident form"))?;
        // SAFETY: no work uses the records yet.
        unsafe { held.write_shared(placement.offset(index), &resident) }
            .map_err(|error| failed(&error))?;
    }
    let bytes = tensor.record_bytes().map_err(|error| failed(&error))?;
    let records =
        crate::experts::Records::rows(&held, bytes, count).map_err(|error| failed(&error))?;
    let [rows, columns] = tensor.matrix.map(|extent| extent as usize);
    let records = SiteRecords::new(records, rows, columns, tensor.resident)
        .map_err(|error| failed(&error))?;
    // The stored values: the resident form is their exact conversion, which
    // the CPU's components decode as the registry does, at the speed the
    // records' count and size ask of a load (the registry's interpreter
    // takes microseconds a value).
    let mut values = Vec::with_capacity(count as usize * rows * columns);
    for index in 0..records.count() {
        values.extend(records.values(index));
    }
    Ok(Held { records, values })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ResolvedNumericalProfile;
    use crate::assessment::CpuForm;
    use crate::planning::RecordTensors;
    use magnitude_family_contracts::GluLimit;

    #[test]
    fn qualification_uses_the_sharpest_matrix_and_all_required_observables() {
        use seismic::PrecisionBound;
        let contract = PrecisionContract::default_fidelity_margin();
        let sharp = Element::bf16();
        let coarse = Element::named("gguf_q4_k").unwrap();
        assert!(compare_output(&contract, sharp, [coarse], &[1.0], &[1.02]).is_ok());
        assert!(compare_output(&contract, sharp, [coarse, Element::i32()], &[1.0], &[1.02]).is_err());
        for weights in [[coarse, sharp], [sharp, coarse]] {
            assert!(compare_output(&contract, sharp, weights, &[1.0], &[1.02]).is_err());
        }
        // A measured match cannot prove exact semantics, and one result
        // cannot provide evidence for two distinct required observables.
        assert!(
            compare_output(&PrecisionContract::Exact, sharp, [coarse], &[1.0], &[1.0]).is_err()
        );
        let two = PrecisionContract::try_per_observable(
            PrecisionBound::fidelity_margin_default(),
            [(ObservableTarget::result(1), vec![PrecisionBound::Exact])],
        )
        .unwrap();
        assert!(compare_output(&two, sharp, [coarse], &[1.0], &[1.0]).is_err());
        assert!(compare_output(&contract, sharp, [coarse], &[0.0], &[-0.0]).is_err());
        assert!(compare_output(&contract, sharp, [coarse], &[f32::NAN], &[f32::INFINITY]).is_err());
    }

    /// Gated + clamped (`GluLimit(10.0)`) low-bit CPU sites matching
    /// `glm-5.3-flash` geometry (`H = 4096`, `F = 1536`, `K = 8`) are admitted
    /// under the standard fidelity margin against
    /// the F64 reference.
    #[test]
    fn gated_clamped_low_bit_cpu_sites_are_admitted() {
        let _placement = crate::test_support::process_placement();
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let charges = seismic::Charges::tally(&device);
        let profile = ResolvedNumericalProfile::standard();
        let limit = Some(GluLimit::new(10.0).unwrap());
        let (hidden, features) = (4096u64, 1536u64);
        for (source_name, resident_name) in [
            ("gguf_iq2_xxs", "iq2xxs@mma16"),
            ("gguf_iq2_xxs", "iq2xxs@rows16"),
            ("gguf_iq3_xxs", "iq3xxs@mma16"),
            ("gguf_iq3_xxs", "iq3xxs@rows16"),
        ] {
            let source = Element::named(source_name)
                .unwrap_or_else(|| panic!("unknown source element {source_name}"));
            let resident = Element::named(resident_name)
                .unwrap_or_else(|| panic!("unknown resident element {resident_name}"));
            let requirement = profile.contract();
            let tensor = |matrix| RecordTensor {
                source,
                resident,
                matrix,
            };
            let request = SiteRequest {
                form: CpuForm {
                    record: RecordTensors {
                        gate: Some(tensor([features, hidden])),
                        up: tensor([features, hidden]),
                        down: tensor([hidden, features]),
                    },
                    choices: 8,
                    experts: 128,
                    function: crate::operators::routed::FUSED_ACTIVATION,
                    limit,
                    expert_output_norm: None,
                    input_basis: false,
                    flight: 2,
                },
                tier: 4,
                activation: Element::bf16(),
                requirement: requirement.clone(),
            };
            let verdict = admit_site(&charges, &request)
                .unwrap_or_else(|error| panic!("{resident_name}: pool failed: {error}"));
            assert!(
                verdict.is_ok(),
                "{resident_name} with GluLimit(10.0) refused: {}",
                verdict.unwrap_err()
            );
            let tight = SiteRequest {
                requirement: PrecisionContract::FidelityMargin {
                    margin_bits: seismic::Finite::from_finite(12.0),
                    floor_rms: seismic::FidelityMargin::CANONICAL.floor_rms,
                },
                ..request
            };
            let refused = admit_site(&charges, &tight)
                .unwrap_or_else(|error| panic!("{resident_name}: pool failed: {error}"));
            let reason = refused.expect_err("12 margin bits must refuse q8 arithmetic");
            eprintln!("{resident_name} GluLimit(10.0) tight check: {reason}");
        }
    }

    /// CPU sites with per-expert output RMSNorm are refused by the unified
    /// `operators::routed::supports_cpu_site` policy (matching decoder builder/bind).
    #[test]
    fn expert_output_norm_cpu_site_is_refused_by_shared_policy() {
        let _placement = crate::test_support::process_placement();
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let charges = seismic::Charges::tally(&device);
        let profile = ResolvedNumericalProfile::standard();
        let source = Element::bf16();
        let resident = Element::bf16();
        let requirement = profile.contract();
        let (hidden, features) = (256u64, 128u64);
        let tensor = |matrix| RecordTensor {
            source,
            resident,
            matrix,
        };
        let request = SiteRequest {
            form: CpuForm {
                record: RecordTensors {
                    gate: Some(tensor([features, hidden])),
                    up: tensor([features, hidden]),
                    down: tensor([hidden, features]),
                },
                choices: 4,
                experts: 16,
                function: crate::operators::routed::FUSED_ACTIVATION,
                limit: None,
                expert_output_norm: Some(1.0e-5f32.to_bits()),
                input_basis: false,
                flight: 2,
            },
            tier: 4,
            activation: Element::bf16(),
            requirement,
        };
        assert!(!crate::experts::site::supported(&request.form));
        let verdict =
            admit_site(&charges, &request).unwrap_or_else(|error| panic!("pool failed: {error}"));
        assert!(
            verdict.is_err(),
            "expert_output_norm site must be refused consistently with decoder supports_cpu_site"
        );
    }

    /// CPU sites with `rht256` input-basis rotation are refused by the unified
    /// `operators::routed::supports_cpu_site` policy (matching decoder builder/bind).
    #[test]
    fn rht256_cpu_site_is_refused_by_shared_policy() {
        let _placement = crate::test_support::process_placement();
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let charges = seismic::Charges::tally(&device);
        let profile = ResolvedNumericalProfile::standard();
        let source = Element::bf16();
        let resident = Element::bf16();
        let requirement = profile.contract();
        let (hidden, features) = (256u64, 256u64);
        let tensor = |matrix| RecordTensor {
            source,
            resident,
            matrix,
        };
        let request = SiteRequest {
            form: CpuForm {
                record: RecordTensors {
                    gate: None,
                    up: tensor([features, hidden]),
                    down: tensor([hidden, features]),
                },
                choices: 4,
                experts: 16,
                function: 2,
                limit: None,
                expert_output_norm: Some(1.0e-5f32.to_bits()),
                input_basis: true,
                flight: 2,
            },
            tier: 4,
            activation: Element::bf16(),
            requirement,
        };
        assert!(!crate::experts::site::supported(&request.form));
        let verdict =
            admit_site(&charges, &request).unwrap_or_else(|error| panic!("pool failed: {error}"));
        assert!(
            verdict.is_err(),
            "rht256 site must be refused consistently with decoder supports_cpu_site"
        );
    }
}
