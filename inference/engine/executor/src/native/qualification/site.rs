//! A streamed layer's CPU site admission: the measurement job,
//! once per sited binding ([`crate::assessment::SiteRequest`]), has the host
//! compute executor (sized as a load's) answer a request of every decode
//! row's choices over the binding's representative records, and compares
//! its output with the reference, f32 math over the stored weights, at the
//! load's numerical requirement, as every device form is (`seismic::admit`).
//! The site is never compared with a device's output. A load runs none of
//! it: it reads the verdict.

use super::super::*;
use crate::experts::{SiteLayer, SiteRecords, SiteScale, SiteScales, SiteShape, SiteTensors};
use crate::assessment::{PendingPrices, PointRequest, Priced, SiteRequest};
use crate::planning::{BankBinding, RecordTensor};
use magnitude_kernels::cpu_library::cpu::lib::core::functions;


/// The verdict the measurement job stored of `binding`'s CPU site of form
/// `form` under `requirement`; pending where it has stored none, as without
/// a `cache` to keep one.
pub(super) fn site_verdict(
    charges: &seismic::Charges,
    binding: &BankBinding,
    form: SiteForm,
    requirement: &seismic::NumericalRequirement,
    cache: Option<&crate::kernel_cache::KernelCache>,
) -> Priced<()> {
    let request = SiteRequest::of(binding, form, requirement.clone());
    let Some(cache) = cache else {
        return Priced::Pending(PendingPrices::load(PointRequest::Site(request)));
    };
    let records = crate::kernel_cache::KernelCache::measurement_records(cache.root());
    request.verdict(charges.device().topology(), charges.device().info(), &records)
}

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
pub(crate) fn admit_site(charges: &seismic::Charges, request: &SiteRequest) -> Result<Result<(), String>, String> {
    let failed = |error: &dyn fmt::Display| error.to_string();
    let to = |value: u64| usize::try_from(value).map_err(|error| failed(&error));
    let shape = SiteShape::of(
        &request.form,
        request.form.input_basis.then_some((
            magnitude_kernels::cpu_library::cpu::lib::core::rht::RHT256_FIXED_SEED,
            0,
        )),
    )?;
    let (rows, choices, hidden, features) = (shape.rows, shape.choices, shape.hidden, shape.features);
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
    let shape = SiteShape { experts: records, ..shape };
    let scale = |seed| pattern(records, seed, 0.5).iter().map(|scale| scale.abs() + 0.5).collect::<std::sync::Arc<[f32]>>();
    let output_norm = shape.expert_output_norm.map(|_| {
        pattern(records * hidden, 19, 0.5)
            .iter()
            .map(|w| w.abs() + 0.5)
            .collect::<std::sync::Arc<[f32]>>()
    });
    let scales = SiteScales {
        gate: held.gate.is_some().then(|| SiteScale::PerExpert(scale(13))),
        up: Some(SiteScale::PerExpert(scale(17))),
        down: None,
        output_norm,
    };
    let layer = SiteLayer::owned(charges, tensors, scales.clone(), shape).map_err(|error| failed(&error))?;
    // No file is read beside a qualification: the read engine needs no core.
    let threads = crate::experts::Machine::discover(&charges.device(), 0.).and_then(|machine| machine.widest()).map_err(|error| failed(&error))?;
    let compute = crate::experts::HostCompute::start(vec![layer], &threads).map_err(|error| failed(&error))?;
    let handle = compute.handle();
    let _flight = handle.flight().expect("a site of one layer");
    let layer = &handle.layers()[0];

    // Normalize the qualification inputs so stage-1 pre-activations (`gate`,
    // `up`) have O(1) variance regardless of the synthetic `finite_source`
    // weight scale (whose RMS can be ~1000x larger than trained weights):
    // Q8 quantization is scale-equivariant, while `GluLimit` clamps at a
    // fixed physical threshold.
    let rms = |values: &[f32]| -> f64 {
        let mean_sq = values.iter().map(|value| f64::from(*value) * f64::from(*value)).sum::<f64>() / values.len().max(1) as f64;
        mean_sq.sqrt()
    };
    let weight_rms = held.gate.as_ref().map_or_else(|| rms(&held.up.values), |gate| rms(&held.up.values).max(rms(&gate.values)));
    let input_scale = if weight_rms > 0.0 && weight_rms.is_finite() {
        ((3.0 / hidden as f64).sqrt() / weight_rms) as f32
    } else {
        1.0
    };
    let values = pattern(rows * hidden, 7, input_scale);
    let weights = pattern(rows * choices, 11, 0.5).iter().map(|weight| weight.abs() + 0.25).collect::<Vec<_>>();
    let entries =
        (0..rows * choices).map(|entry| (entry / choices, entry % records, weights[entry], entry % records)).collect::<Vec<_>>();
    let step = 1;
    let slot = shape.slot(step);
    layer.request(step, &entries, &values);
    // A request is answered: every taken one ends in its answer.
    let ready = loop {
        match layer.ready(slot) {
            0 => std::hint::spin_loop(),
            ready => break ready,
        }
    };
    if ready != step {
        let reasons = handle.take_site_failure(step).map_or_else(Vec::new, |failure| failure.reasons);
        return Err(format!("the CPU pool failed its request: {}", reasons.join("; ")));
    }
    let output = layer.output(slot);

    // The reference: f32 math over the stored values, each dot summed in
    // f64 and rounded once.
    let dot = |weights: &[f32], x: &[f32]| weights.iter().zip(x).map(|(w, x)| f64::from(*w) * f64::from(*x)).sum::<f64>() as f32;
    let mut reference = vec![0.0f32; rows * hidden];
    let glu = crate::experts::gated(request.form.function, request.form.limit);
    let mut x_rot = vec![0.0f32; hidden];
    for &(row, record, weight, expert) in &entries {
        let x_raw = &values[row * hidden..(row + 1) * hidden];
        let x: &[f32] = if let Some((seed, layer)) = shape.input_basis {
            x_rot.copy_from_slice(x_raw);
            magnitude_kernels::cpu_library::cpu::lib::core::rht::transform_row_f32(
                &mut x_rot,
                seed,
                layer,
                magnitude_kernels::constants::RHT_ROLE_UP as u32,
                0,
            );
            &x_rot
        } else {
            x_raw
        };
        fn matrix(held: &Held, record: usize, row: usize, width: usize) -> &[f32] {
            &held.values[(record * held.records.rows + row) * width..][..width]
        }
        let scaled = |scales: &Option<SiteScale>, sum: f32| match scales {
            None => sum,
            Some(SiteScale::PerExpert(scales)) => scales[expert] * sum,
            Some(SiteScale::PerRow { .. }) => unreachable!("qualification uses per-expert scales"),
        };
        let mut product = (0..features)
            .map(|feature| {
                let up = scaled(&scales.up, dot(matrix(&held.up, record, feature, hidden), x));
                match &held.gate {
                    Some(gate) => {
                        let gate = scaled(&scales.gate, dot(matrix(gate, record, feature, hidden), x));
                        glu(gate, up)
                    }
                    None => functions::activate(request.form.function, up),
                }
            })
            .collect::<Vec<_>>();
        if let Some((seed, layer)) = shape.input_basis {
            magnitude_kernels::cpu_library::cpu::lib::core::rht::transform_row_f32(
                &mut product,
                seed,
                layer,
                magnitude_kernels::constants::RHT_ROLE_DOWN as u32,
                0,
            );
        }
        let mut down = (0..hidden)
            .map(|channel| dot(matrix(&held.down, record, channel, features), &product))
            .collect::<Vec<_>>();
        if let (Some(eps_bits), Some(norm_weights)) = (shape.expert_output_norm, &scales.output_norm) {
            let eps = f32::from_bits(eps_bits);
            let mean_sq = down.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / hidden as f64;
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
    let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    let activation = request.activation.dtype().filter(|dtype| dtype.is_float());
    let comparison = seismic::SubjectComparison::of_values(seismic::DType::F32, &bits(&reference), &bits(&output), activation);
    let observation = seismic::NumericalObservation {
        point: "site".into(),
        key: seismic::LaunchKey { launches: Vec::new(), values: Default::default() },
        rotations: vec![vec![seismic::SubjectMeasurement { subject: "value".into(), comparison }]],
    };
    Ok(seismic::admit(&observation, &request.requirement)
        .map(|_| ())
        .map_err(|refusal| format!("the precision system refused its arithmetic against the reference: {refusal}")))
}

/// `count` deterministic values in `[-scale, scale)` of seed `seed`.
fn pattern(count: usize, seed: u32, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|index| ((index as u32).wrapping_mul(2_654_435_761).wrapping_add(seed.wrapping_mul(40_503)) >> 8) as f32 / (1u32 << 24) as f32)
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
fn held_records(charges: &seismic::Charges, tensor: RecordTensor, count: u64, seed: u64) -> Result<Held, String> {
    let failed = |error: &dyn fmt::Display| error.to_string();
    let [n, k] = tensor.matrix;
    let record = [1, n, k];
    let stored_bytes = usize::try_from(tensor.stored_bytes().map_err(|error| failed(&error))?).map_err(|error| failed(&error))?;
    let held = Tensor::shared(charges, tensor.resident, &[count, n, k]).map_err(|error| failed(&error))?;
    let placement = held.record_placement().ok_or_else(|| failed(&"tier records the host does not place"))?;
    for index in 0..count {
        let seed = (seed * 131 + index) as u32;
        let stored = match tensor.source.dtype() {
            Some(dtype) if dtype.is_float() => {
                let values = pattern((n * k) as usize, seed, 0.5).iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
                tensor.source.repack_host(Element::f32(), &record, &values)
            }
            _ => {
                let bytes = pattern(stored_bytes, seed, 1.0).iter().map(|value| (value * 127.0) as i8 as u8).collect();
                tensor.resident.finite_source(tensor.source, &record, bytes)
            }
        }
        .ok_or_else(|| failed(&format!("no representative {} record", tensor.source.name())))?;
        let resident = tensor
            .resident
            .repack_host(tensor.source, &record, &stored)
            .ok_or_else(|| failed(&"the stored record has no conversion into its resident form"))?;
        // SAFETY: no work uses the records yet.
        unsafe { held.write_shared(placement.offset(index), &resident) }.map_err(|error| failed(&error))?;
    }
    let bytes = tensor.record_bytes().map_err(|error| failed(&error))?;
    let records = crate::experts::Records::rows(&held, bytes, count).map_err(|error| failed(&error))?;
    let [rows, columns] = tensor.matrix.map(|extent| extent as usize);
    let records = SiteRecords::new(records, rows, columns, tensor.resident).map_err(|error| failed(&error))?;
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
    use crate::assessment::{CpuForm, SiteRequest};
    use crate::planning::RecordTensors;
    use magnitude_family_contracts::GluLimit;

    /// Gated + clamped (`GluLimit(10.0)`) low-bit CPU sites matching
    /// `glm-5.3-flash` geometry (`H = 4096`, `F = 1536`, `K = 8`) are admitted
    /// under the standard BF16 precision requirement (`alpha = 8.0`) against
    /// the F64 reference.
    #[test]
    fn gated_clamped_low_bit_cpu_sites_are_admitted() {
        let _placement = crate::test_support::process_placement();
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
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
            let source = Element::named(source_name).unwrap_or_else(|| panic!("unknown source element {source_name}"));
            let resident = Element::named(resident_name).unwrap_or_else(|| panic!("unknown resident element {resident_name}"));
            let requirement = profile.requirement_with_weights(Some(seismic::DType::BF16), [resident]);
            let tensor = |matrix| RecordTensor { source, resident, matrix };
            let request = SiteRequest {
                form: CpuForm {
                    record: RecordTensors {
                        gate: Some(tensor([features, hidden])),
                        up: tensor([features, hidden]),
                        down: tensor([hidden, features]),
                    },
                    choices: 8,
                    experts: 128,
                    function: functions::SILU,
                    limit,
                    expert_output_norm: None,
                    input_basis: false,
                    flight: 2,
                    widest: magnitude_kernels::constants::VERIFY_ROWS * 8,
                },
                tier: 4,
                activation: Element::bf16(),
                requirement: requirement.clone(),
            };
            let verdict = admit_site(&charges, &request).unwrap_or_else(|error| panic!("{resident_name}: pool failed: {error}"));
            assert!(verdict.is_ok(), "{resident_name} with GluLimit(10.0) refused: {}", verdict.unwrap_err());
            let tight = SiteRequest {
                requirement: seismic::NumericalRequirement::FidelityMargin {
                    margin_bits: 12.0,
                    activation: Some(seismic::DType::BF16),
                    weight_noise: None,
                },
                ..request
            };
            let refused = admit_site(&charges, &tight).unwrap_or_else(|error| panic!("{resident_name}: pool failed: {error}"));
            let reason = refused.expect_err("alpha 0.01 must refuse q8 arithmetic");
            eprintln!("{resident_name} GluLimit(10.0) tight check: {reason}");
        }
    }

    /// CPU sites with per-expert output RMSNorm are admitted identically to
    /// unnormalized sites under the standard BF16 precision requirement.
    #[test]
    fn expert_output_norm_cpu_site_is_admitted() {
        let _placement = crate::test_support::process_placement();
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let profile = ResolvedNumericalProfile::standard();
        let source = Element::bf16();
        let resident = Element::bf16();
        let requirement = profile.requirement_with_weights(Some(seismic::DType::BF16), [resident]);
        let (hidden, features) = (256u64, 128u64);
        let tensor = |matrix| RecordTensor { source, resident, matrix };
        let request = SiteRequest {
            form: CpuForm {
                record: RecordTensors {
                    gate: Some(tensor([features, hidden])),
                    up: tensor([features, hidden]),
                    down: tensor([hidden, features]),
                },
                choices: 4,
                experts: 16,
                function: functions::SILU,
                limit: None,
                expert_output_norm: Some(1.0e-5f32.to_bits()),
                input_basis: false,
                flight: 2,
                widest: magnitude_kernels::constants::VERIFY_ROWS * 4,
            },
            tier: 4,
            activation: Element::bf16(),
            requirement,
        };
        let verdict = admit_site(&charges, &request).unwrap_or_else(|error| panic!("pool failed: {error}"));
        assert!(verdict.is_ok(), "expert_output_norm site refused: {}", verdict.unwrap_err());
    }

    /// CPU sites with `rht256` input-basis rotation and per-expert output
    /// RMSNorm (plain expansion) are admitted under the standard BF16 precision
    /// requirement.
    #[test]
    fn rht256_cpu_site_is_admitted() {
        let _placement = crate::test_support::process_placement();
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let profile = ResolvedNumericalProfile::standard();
        let source = Element::bf16();
        let resident = Element::bf16();
        let requirement = profile.requirement_with_weights(Some(seismic::DType::BF16), [resident]);
        let (hidden, features) = (256u64, 256u64);
        let tensor = |matrix| RecordTensor { source, resident, matrix };
        let request = SiteRequest {
            form: CpuForm {
                record: RecordTensors {
                    gate: None,
                    up: tensor([features, hidden]),
                    down: tensor([hidden, features]),
                },
                choices: 4,
                experts: 16,
                function: functions::RELU_SQUARED,
                limit: None,
                expert_output_norm: Some(1.0e-5f32.to_bits()),
                input_basis: true,
                flight: 2,
                widest: magnitude_kernels::constants::VERIFY_ROWS * 4,
            },
            tier: 4,
            activation: Element::bf16(),
            requirement,
        };
        let verdict = admit_site(&charges, &request).unwrap_or_else(|error| panic!("pool failed: {error}"));
        assert!(verdict.is_ok(), "rht256 site refused: {}", verdict.unwrap_err());
    }

    /// Fused `BankedFeedForward::Routed` propagates `RoutedBinding::input_basis`
    /// through `SiteForm::of` -> `CpuForm::of` -> `SiteShape::of` (regression for
    /// `rtx3090` load crash on rotated `EQ4`/`EQ1` models), and rotated (`rht256`)
    /// Elastic Trellis CPU sites (`el4p1`, `el4p4`, `el6`) are admitted under the
    /// standard BF16 precision requirement.
    #[test]
    fn fused_routed_rht256_site_form_and_elastic_trellis_sites_are_admitted() {
        let _placement = crate::test_support::process_placement();
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let profile = ResolvedNumericalProfile::standard();
        let (hidden, features) = (512u64, 256u64);
        let rht_seed = magnitude_kernels::cpu_library::cpu::lib::core::rht::RHT256_FIXED_SEED;

        for (source_name, resident_name) in [
            ("gguf_elastic_1", "el4p1@mma16"),
            ("gguf_elastic_4", "el4p4@mma16"),
            ("gguf_elastic_6", "el6@mma16"),
        ] {
            let source = Element::named(source_name).unwrap_or_else(|| panic!("unknown source {source_name}"));
            let resident = Element::named(resident_name).unwrap_or_else(|| panic!("unknown resident {resident_name}"));
            let tensor = |matrix| RecordTensor { source, resident, matrix };
            let bank = BankBinding {
                record: RecordTensors {
                    gate: Some(tensor([features, hidden])),
                    up: tensor([features, hidden]),
                    down: tensor([hidden, features]),
                },
                records: 16,
                experts: 16,
                selected: 4,
                staging: 8,
                round_records: 4,
                widest: 16,
                window_slots: 2,
                window_rounds: 2,
                conveyor: 8,
                tier: 8,
                placer: crate::planning::Placer::Tier,
                words: crate::planning::RegionWords {
                    choices: 4 * magnitude_kernels::constants::VERIFY_ROWS,
                    rounds: 2,
                    flight: 2,
                    sites: 2,
                },
            };
            let routed = crate::RoutedBinding {
                hidden,
                experts: 16,
                local_experts: 16,
                selected: 4,
                features,
                shared: 256,
                normalize_selected: true,
                norm: Element::bf16(),
                router: Element::bf16(),
                expert_gate: resident,
                expert_up: resident,
                expert_down: resident,
                shared_gate: Element::bf16(),
                shared_up: Element::bf16(),
                shared_down: Element::bf16(),
                activation: Element::bf16(),
                scales: Default::default(),
                shared_scales: [0; 3],
                input_basis: true,
                expert_rht: 1,
                shared_rht_up: 0,
                shared_rht_down: 0,
            };
            let site_form = SiteForm::of(crate::planning::BankedFeedForward::Routed(routed));
            assert!(site_form.input_basis, "SiteForm::of(Routed) must propagate input_basis=true");
            let cpu_form = CpuForm::of(&bank, site_form);
            assert!(cpu_form.input_basis, "CpuForm::of must retain input_basis=true");
            let shape = SiteShape::of(&cpu_form, Some((rht_seed, 0)))
                .unwrap_or_else(|e| panic!("{resident_name}: SiteShape::of failed: {e}"));
            assert_eq!(shape.input_basis, Some((rht_seed, 0)));
            assert!(
                SiteShape::of(&cpu_form, None).is_err(),
                "SiteShape::of must reject disagreeing layer input_basis=None"
            );

            let unrotated_form = SiteForm::of(crate::planning::BankedFeedForward::Routed(crate::RoutedBinding {
                input_basis: false,
                expert_rht: 0,
                ..routed
            }));
            assert!(!unrotated_form.input_basis);
            let unrotated_cpu = CpuForm::of(&bank, unrotated_form);
            assert!(SiteShape::of(&unrotated_cpu, None).is_ok());
            assert!(SiteShape::of(&unrotated_cpu, Some((rht_seed, 0))).is_err());

            let requirement = profile.requirement_with_weights(Some(seismic::DType::BF16), [resident]);
            let request = SiteRequest::of(&bank, site_form, requirement);
            let verdict = admit_site(&charges, &request)
                .unwrap_or_else(|error| panic!("{resident_name}: pool failed: {error}"));
            assert!(
                verdict.is_ok(),
                "{resident_name} rotated rht256 site refused: {}",
                verdict.unwrap_err()
            );
        }
    }
}
