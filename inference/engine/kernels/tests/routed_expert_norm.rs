//! Per-expert norm (`routed_expert_norm`) and resident `FLIGHT == 0`
//! `routed_down_project` -> `routed_expert_norm` -> `routed_down_sited`
//! parity tests on the host GPU backend and CPU.

mod common;
mod declared;

use magnitude_kernels::{
    constants, routed_down_norm_combine, routed_down_project, routed_down_sited, routed_expert_norm, routed_up_part,
};
use seismic_lang::{
    checked::CheckedModule,
    entry::ElementBindings,
    failure::SourceTermination,
    interp::{Arg, Interpreter, OracleOutcome, OutcomeValue, TensorData},
    reference_math::ReferenceScalar,
    registry,
    types::DType,
};

enum Input {
    Tensor(DType, Vec<usize>, Vec<f64>),
    F32(f32),
    I32(i32),
}

fn floats(dtype: DType, shape: &[usize], values: &[f32]) -> Input {
    Input::Tensor(dtype, shape.to_vec(), values.iter().map(|v| f64::from(*v)).collect())
}

fn ints(shape: &[usize], values: &[i32]) -> Input {
    Input::Tensor(DType::I32, shape.to_vec(), values.iter().map(|v| f64::from(*v)).collect())
}

fn interpret(module: &CheckedModule, name: &str, bindings: &[(&str, DType)], inputs: Vec<Input>) -> Vec<f64> {
    let elements = bindings
        .iter()
        .fold(ElementBindings::new(), |elements, (name, dtype)| elements.bind(name, registry::dense(*dtype)));
    let logical = module.entry(module.entry_named(name).unwrap(), &elements).unwrap();
    let mut interpreter = Interpreter::new(&logical);
    let arguments = inputs
        .into_iter()
        .map(|input| match input {
            Input::Tensor(dtype, shape, values) => {
                Arg::Tensor(interpreter.add_tensor(TensorData::dense(dtype, shape, values)))
            }
            Input::F32(value) => Arg::Scalar(ReferenceScalar::F32(value.to_bits())),
            Input::I32(value) => Arg::Scalar(ReferenceScalar::I32(value)),
        })
        .collect::<Vec<_>>();
    let outcome: OracleOutcome =
        interpreter.run(&arguments).unwrap_or_else(|error| panic!("{name} interpreter error: {error}"));
    if let SourceTermination::Failed(failure) = outcome.termination() {
        panic!("{name} failed: {failure}");
    }
    if let Some(result) = outcome.results().next() {
        let OutcomeValue::Tensor(tensor) = result.value() else { panic!("tensor result") };
        return (0..tensor.element_count()).map(|i| tensor.read(i).unwrap()).collect();
    }
    let mutated = outcome.inputs().last().expect("mutated tensor input");
    let tensor = mutated.tensor();
    (0..tensor.element_count()).map(|i| tensor.read(i).unwrap()).collect()
}

fn pattern(count: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn stored(dtype: DType, values: &[f32]) -> Vec<f32> {
    match dtype {
        DType::F32 => values.to_vec(),
        DType::BF16 => values.iter().map(|v| registry::bf16_round(*v)).collect(),
        DType::F16 => values.iter().map(|v| registry::f16_round(*v)).collect(),
        other => panic!("unsupported element {other:?}"),
    }
}

fn element(dtype: DType) -> seismic::Element {
    match dtype {
        DType::F32 => seismic::Element::f32(),
        DType::BF16 => seismic::Element::bf16(),
        DType::F16 => seismic::Element::f16(),
        other => panic!("unsupported element {other:?}"),
    }
}

fn tensor(device: &seismic::Device, dtype: DType, shape: &[u64], values: &[f32]) -> seismic::Tensor {
    let charges = seismic::Charges::tally(device);
    let bytes = match dtype {
        DType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        DType::BF16 => values
            .iter()
            .flat_map(|v| ((registry::bf16_round(*v).to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        DType::F16 => values.iter().flat_map(|v| registry::f16_bits(*v).to_le_bytes()).collect(),
        other => panic!("unsupported element {other:?}"),
    };
    seismic::Tensor::from_host(&charges, element(dtype), shape, &bytes).unwrap()
}

fn i32_tensor(device: &seismic::Device, shape: &[u64], values: &[i32]) -> seismic::Tensor {
    let charges = seismic::Charges::tally(device);
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    seismic::Tensor::from_host(&charges, seismic::Element::i32(), shape, &bytes).unwrap()
}

fn read_floats(dtype: DType, tensor: &seismic::Tensor) -> Vec<f32> {
    let raw = tensor.read_to_host().unwrap();
    match dtype {
        DType::F32 => raw
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect(),
        DType::BF16 => raw
            .chunks_exact(2)
            .map(|bytes| f32::from_bits(u32::from(u16::from_le_bytes(bytes.try_into().unwrap())) << 16))
            .collect(),
        DType::F16 => raw
            .chunks_exact(2)
            .map(|bytes| registry::f16_to_f32(u16::from_le_bytes(bytes.try_into().unwrap())))
            .collect(),
        other => panic!("unsupported element {other:?}"),
    }
}

fn devices() -> Vec<seismic::Device> {
    use seismic::BackendName::{Cpu, Cuda, Metal, Vulkan};
    seismic_native_tests::first_and_cpu(&[Cuda, Metal], &[Cuda, Metal, Vulkan, Cpu])
}

#[test]
fn native_routed_expert_norm_matches_portable_body() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for (blocks, tile, width, num_experts, act_dtype, norm_dtype) in [
            (4usize, 1usize, 1536usize, 8usize, DType::BF16, DType::F32),
            (5, 3, 2816, 6, DType::F32, DType::BF16),
            // Uncached path (> 8192) + non-multiple-of-8 tail.
            (3, 2, 8453, 4, DType::BF16, DType::BF16),
        ] {
            let mut rows = stored(act_dtype, &pattern(blocks * tile * width, 61, 20.0));
            // Make one live row all-zero to test zero-row handling.
            rows[..width].fill(0.0);
            let norm = stored(norm_dtype, &pattern(num_experts * width, 67, 2.0));
            // Include valid experts plus out-of-range (< 0 and >= E) unused blocks.
            let experts: Vec<i32> = (0..blocks)
                .map(|b| match b {
                    0 => 0,
                    b if b + 1 == blocks => -1,
                    b if b + 2 == blocks && blocks >= 4 => num_experts as i32,
                    b => (b % num_experts) as i32,
                })
                .collect();
            let used = [blocks as i32];
            let epsilon = 1e-6f32;
            let init_result = vec![0.0f32; blocks * tile * width];
            let expected = interpret(
                module,
                "routed_expert_norm",
                &[("A", act_dtype), ("NW", norm_dtype)],
                vec![
                    floats(act_dtype, &[blocks, tile, width], &rows),
                    ints(&[blocks], &experts),
                    ints(&[1], &used),
                    floats(norm_dtype, &[num_experts, width], &norm),
                    ints(&[0, constants::MAP_WORDS as usize], &[]),
                    ints(&[0], &[]),
                    Input::F32(epsilon),
                    floats(act_dtype, &[blocks, tile, width], &init_result),
                ],
            );
            let kernel = declared::prepared(
                &device,
                &routed_expert_norm::native_entry_with(routed_expert_norm::Elements {
                    A: element(act_dtype),
                    NW: element(norm_dtype),
                }),
                &seismic::NativeSpecialization::new(),
            )
            .unwrap();
            let empty_map = i32_tensor(&device, &[0, constants::MAP_WORDS], &[]);
            let empty_step = i32_tensor(&device, &[0], &[]);
            let mut out = tensor(&device, act_dtype, &[blocks as u64, tile as u64, width as u64], &init_result);
            kernel
                .call(&charges, routed_expert_norm::Args {
                    rows: &tensor(&device, act_dtype, &[blocks as u64, tile as u64, width as u64], &rows),
                    experts: &i32_tensor(&device, &[blocks as u64], &experts),
                    used: &i32_tensor(&device, &[1], &used),
                    norm: &tensor(&device, norm_dtype, &[num_experts as u64, width as u64], &norm),
                    map: &empty_map,
                    step: &empty_step,
                    epsilon,
                    result: &mut out,
                })
                .unwrap();
            let actual = read_floats(act_dtype, &out);
            assert_eq!(actual.len(), expected.len());
            let tol = match act_dtype {
                DType::F32 => 4e-6,
                DType::BF16 => 1e-2,
                _ => unreachable!(),
            };
            for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                let err = (f64::from(a) - e).abs();
                assert!(
                    err <= tol * e.abs().max(1.0),
                    "{:?} routed_expert_norm B={blocks} T={tile} H={width} A={act_dtype:?} NW={norm_dtype:?} [{idx}]: actual {a} vs expected {e}",
                    device.backend()
                );
            }
        }
    }
}

#[test]
fn native_resident_flight0_down_project_expert_norm_sited_pipeline() {
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let (m, h, e, k, f) = (2u64, 512u64, 4u64, 2u64, 256u64);
        let bf16 = seismic::Element::bf16();
        let f32_el = seismic::Element::f32();
        let i32_el = seismic::Element::i32();
        let is_cpu = device.backend() == seismic::BackendName::Cpu;

        let mut proj_spec = seismic::NativeSpecialization::new();
        let mut sited_spec = seismic::NativeSpecialization::new();
        if !is_cpu {
            proj_spec = proj_spec
                .with_static("H", h)
                .with_static("K", k)
                .with_static("F", f)
                .with_static("DS", 0)
                .with_static("DR", 0);
            sited_spec = sited_spec.with_static("H", h).with_static("K", k);
        }

        let project = declared::prepared(
            &device,
            &routed_down_project::native_entry_with(routed_down_project::Elements { A: bf16, EDW: bf16 }),
            &proj_spec,
        )
        .unwrap();
        let expert_norm = declared::prepared(
            &device,
            &routed_expert_norm::native_entry_with(routed_expert_norm::Elements { A: bf16, NW: f32_el }),
            &seismic::NativeSpecialization::new(),
        )
        .unwrap();
        let sited = declared::prepared(
            &device,
            &routed_down_sited::native_entry_with(routed_down_sited::Elements { A: bf16, R: f32_el }),
            &sited_spec,
        )
        .unwrap();

        let routes_vals = vec![0i32, 2, 1, 3];
        let product_vals = stored(DType::BF16, &pattern((m * k * f) as usize, 71, 1.0));
        let down_vals = stored(DType::BF16, &pattern((e * h * f) as usize, 73, 0.25));
        let norm_vals = pattern((e * h) as usize, 79, 1.5);
        let base_vals = pattern((m * h) as usize, 83, 1.0);
        let weights_vals = vec![0.6f32, 0.4, 0.3, 0.7];
        let epsilon = 1e-6f32;

        let product = tensor(&device, DType::BF16, &[m, k, f], &product_vals);
        let routes = i32_tensor(&device, &[m, k], &routes_vals);
        // Resident decode: XS = 0 so decode_source reads routes[row, slot] directly.
        let sources = seismic::Tensor::zeros(&charges, i32_el, &[0, m, k]).unwrap();
        let expert_down = tensor(&device, DType::BF16, &[e, h, f], &down_vals);
        let tier_down = seismic::Tensor::zeros(&charges, bf16, &[0, h, f]).unwrap();
        let down_scale = tensor(&device, DType::F32, &[0, 0], &[]);
        // FLIGHT = 0, P = 0: empty routing table, zero step.
        let empty_routing = seismic::Tensor::zeros(&charges, i32_el, &[0, constants::ROUTING_WORDS(0)]).unwrap();
        let step = seismic::Tensor::zeros(&charges, i32_el, &[constants::STEP_WORDS]).unwrap();
        let mut published = seismic::Tensor::zeros(&charges, bf16, &[m, k, h]).unwrap();

        project
            .call(&charges, routed_down_project::Args {
                product: &product,
                routes: &routes,
                sources: &sources,
                expert_down: &expert_down,
                tier_down: &tier_down,
                down_scale: &down_scale,
                routing: &empty_routing,
                step: &step,
                mode: 0,
                published: &mut published,
            })
            .unwrap();

        // Reshape published [M, K, H] as [M*K, 1, H] and routes [M, K] as [M*K].
        let pub_vals = read_floats(DType::BF16, &published);
        let used = i32_tensor(&device, &[1], &[(m * k) as i32]);
        let empty_map = i32_tensor(&device, &[0, constants::MAP_WORDS], &[]);
        let empty_step = i32_tensor(&device, &[0], &[]);
        let mut normed = seismic::Tensor::zeros(&charges, bf16, &[m * k, 1, h]).unwrap();
        expert_norm
            .call(&charges, routed_expert_norm::Args {
                rows: &tensor(&device, DType::BF16, &[m * k, 1, h], &pub_vals),
                experts: &i32_tensor(&device, &[m * k], &routes_vals),
                used: &used,
                norm: &tensor(&device, DType::F32, &[e, h], &norm_vals),
                map: &empty_map,
                step: &empty_step,
                epsilon,
                result: &mut normed,
            })
            .unwrap();
        let normed_vals = read_floats(DType::BF16, &normed);

        let empty_site = seismic::Tensor::zeros(&charges, i32_el, &[0, 0]).unwrap();
        let empty_site_out = seismic::Tensor::zeros(&charges, f32_el, &[0, constants::VERIFY_ROWS, h]).unwrap();
        let base_t = tensor(&device, DType::F32, &[m, h], &base_vals);
        let normed_t = tensor(&device, DType::BF16, &[m, k, h], &normed_vals);
        let weights_t = tensor(&device, DType::F32, &[m, k], &weights_vals);

        let mut graph = device.native_graph();
        let park_port = graph.timeline(seismic::timeline::Park);
        let mut port = |t: &seismic::Tensor| graph.port(t.element(), &t.extents()).unwrap();
        let base_p = port(&base_t);
        let pub_p = port(&normed_t);
        let src_p = port(&sources);
        let w_p = port(&weights_t);
        let step_p = port(&step);
        let mut site_p = port(&empty_site);
        let site_out_p = port(&empty_site_out);
        let outcome = graph
            .enqueue(
                &sited,
                routed_down_sited::WorkflowArgs {
                    base: base_p.tensor().into(),
                    published: pub_p.tensor().into(),
                    sources: src_p.tensor().into(),
                    weights: w_p.tensor().into(),
                    step: step_p.tensor().into(),
                    site: site_p.tensor_mut().into(),
                    site_output: site_out_p.tensor().into(),
                },
            )
            .unwrap();
        graph.export(&outcome.value).unwrap();
        let plan = graph.seal().unwrap();
        let family = seismic::NativeGraphFamily::new(std::slice::from_ref(&plan), 1).unwrap();
        let arena = seismic::NativeExecutionArena::new(&charges, family.workspace_bytes()).unwrap();
        let mut slot = family.new_slot_in(&charges, &arena, &[family.upload_bytes()]).unwrap();
        let mut bindings = plan.bindings();
        bindings.set_answered(park_port).unwrap();
        for (p, t) in [
            (&base_p, &base_t),
            (&pub_p, &normed_t),
            (&src_p, &sources),
            (&w_p, &weights_t),
            (&step_p, &step),
            (&site_p, &empty_site),
            (&site_out_p, &empty_site_out),
        ] {
            bindings.set(&charges, p, t).unwrap();
        }
        let mut sequence = device.native_sequence(seismic::NativeQueue::Compute);
        let mut active = slot.activate(&plan).unwrap();
        let outputs = active
            .attach(bindings, plan.new_outputs(&charges).unwrap())
            .unwrap()
            .queue(&mut sequence)
            .unwrap();
        sequence.submit().unwrap().wait().unwrap();
        let combined = outputs.exported(&outcome.value).unwrap();
        let actual = read_floats(DType::F32, &combined);

        // Reference calculation in F64/F32.
        for row in 0..m as usize {
            for col in 0..h as usize {
                let mut acc = 0.0f32;
                for slot in 0..k as usize {
                    let expert = routes_vals[row * k as usize + slot] as usize;
                    let p_row = &product_vals[(row * k as usize + slot) * f as usize..][..f as usize];
                    // Compute all H outputs of this expert to get its RMS inverse.
                    let mut proj_col = 0.0f64;
                    for feat in 0..f as usize {
                        proj_col += f64::from(p_row[feat])
                            * f64::from(down_vals[(expert * h as usize + col) * f as usize + feat]);
                    }
                    let proj_bf16 = registry::bf16_round(proj_col as f32);
                    // Check published matches projection closely.
                    let pub_v = pub_vals[(row * k as usize + slot) * h as usize + col];
                    assert!(
                        (pub_v - proj_bf16).abs() <= 1e-1 * proj_bf16.abs().max(1.0),
                        "{:?} routed_down_project mismatch at ({row}, {slot}, {col}): {pub_v} vs {proj_bf16}",
                        device.backend()
                    );
                    acc = weights_vals[row * k as usize + slot].mul_add(normed_vals[(row * k as usize + slot) * h as usize + col], acc);
                }
                let expected = base_vals[row * h as usize + col] + acc;
                let got = actual[row * h as usize + col];
                assert!(
                    (got - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                    "{:?} routed_down_sited FLIGHT=0 mismatch at ({row}, {col}): {got} vs {expected}",
                    device.backend()
                );
            }
        }
    }
}

#[test]
fn cpu_routed_down_sited_requires_matching_slot_request_and_answer() {
    for device in seismic_native_tests::devices(&[seismic::BackendName::Cpu]) {
        let charges = seismic::Charges::tally(&device);
        let (m, h, k, flight) = (2u64, 64u64, 2u64, 4u64);
        let xs = constants::SOURCE_SITE + 1;
        let sw = constants::SLOT_PAYLOAD;
        let bf16 = seismic::Element::bf16();
        let f32_el = seismic::Element::f32();

        let sited = declared::prepared(
            &device,
            &routed_down_sited::native_entry_with(routed_down_sited::Elements { A: bf16, R: f32_el }),
            &seismic::NativeSpecialization::new(),
        )
        .unwrap();

        let q: u64 = (1u64 << 32) | 5u64;
        let slot_idx = (q % flight) as usize;
        let mut step_vals = vec![0i32; constants::STEP_WORDS as usize];
        step_vals[constants::STEP_LOW as usize] = (q & 0xffff_ffff) as u32 as i32;
        step_vals[constants::STEP_HIGH as usize] = (q >> 32) as u32 as i32;

        let mut sources_vals = vec![-1i32; (xs * m * k) as usize];
        // Mark one choice as CPU-sited so `any_sited` is true.
        sources_vals[(constants::SOURCE_SITE * m * k) as usize] = 0;

        let base_vals = pattern((m * h) as usize, 101, 1.0);
        let pub_vals = stored(DType::BF16, &pattern((m * k * h) as usize, 103, 1.0));
        let weights_vals = vec![0.6f32, 0.4, 0.3, 0.7];
        let mut site_out_vals = vec![0.0f32; (flight * constants::VERIFY_ROWS * h) as usize];
        for row in 0..m as usize {
            for col in 0..h as usize {
                let idx = (slot_idx * constants::VERIFY_ROWS as usize + row) * h as usize + col;
                site_out_vals[idx] = 50.0 + (row * h as usize + col) as f32 * 0.25;
            }
        }

        let base_t = tensor(&device, DType::F32, &[m, h], &base_vals);
        let pub_t = tensor(&device, DType::BF16, &[m, k, h], &pub_vals);
        let src_t = i32_tensor(&device, &[xs, m, k], &sources_vals);
        let w_t = tensor(&device, DType::F32, &[m, k], &weights_vals);
        let step_t = i32_tensor(&device, &[constants::STEP_WORDS], &step_vals);
        let site_out_t = tensor(&device, DType::F32, &[flight, constants::VERIFY_ROWS, h], &site_out_vals);

        let run_sited = |req: u64, ans: u64| -> Vec<f32> {
            let mut site_vals = vec![0i32; (flight * sw) as usize];
            let base = slot_idx * sw as usize;
            site_vals[base + constants::SLOT_REQUEST as usize] = (req & 0xffff_ffff) as u32 as i32;
            site_vals[base + constants::SLOT_REQUEST as usize + 1] = (req >> 32) as u32 as i32;
            site_vals[base + constants::SLOT_ANSWER as usize] = (ans & 0xffff_ffff) as u32 as i32;
            site_vals[base + constants::SLOT_ANSWER as usize + 1] = (ans >> 32) as u32 as i32;
            let site_t = i32_tensor(&device, &[flight, sw], &site_vals);

            let mut graph = device.native_graph();
            let park_port = graph.timeline(seismic::timeline::Park);
            let mut port = |t: &seismic::Tensor| graph.port(t.element(), &t.extents()).unwrap();
            let base_p = port(&base_t);
            let pub_p = port(&pub_t);
            let src_p = port(&src_t);
            let w_p = port(&w_t);
            let step_p = port(&step_t);
            let mut site_p = port(&site_t);
            let site_out_p = port(&site_out_t);
            let outcome = graph
                .enqueue(
                    &sited,
                    routed_down_sited::WorkflowArgs {
                        base: base_p.tensor().into(),
                        published: pub_p.tensor().into(),
                        sources: src_p.tensor().into(),
                        weights: w_p.tensor().into(),
                        step: step_p.tensor().into(),
                        site: site_p.tensor_mut().into(),
                        site_output: site_out_p.tensor().into(),
                    },
                )
                .unwrap();
            graph.export(&outcome.value).unwrap();
            let plan = graph.seal().unwrap();
            let family = seismic::NativeGraphFamily::new(std::slice::from_ref(&plan), 1).unwrap();
            let arena = seismic::NativeExecutionArena::new(&charges, family.workspace_bytes()).unwrap();
            let mut slot = family.new_slot_in(&charges, &arena, &[family.upload_bytes()]).unwrap();
            let mut bindings = plan.bindings();
            bindings.set_answered(park_port).unwrap();
            for (p, t) in [
                (&base_p, &base_t),
                (&pub_p, &pub_t),
                (&src_p, &src_t),
                (&w_p, &w_t),
                (&step_p, &step_t),
                (&site_p, &site_t),
                (&site_out_p, &site_out_t),
            ] {
                bindings.set(&charges, p, t).unwrap();
            }
            let mut sequence = device.native_sequence(seismic::NativeQueue::Compute);
            let mut active = slot.activate(&plan).unwrap();
            let outputs = active
                .attach(bindings, plan.new_outputs(&charges).unwrap())
                .unwrap()
                .queue(&mut sequence)
                .unwrap();
            sequence.submit().unwrap().wait().unwrap();
            let combined = outputs.exported(&outcome.value).unwrap();
            read_floats(DType::F32, &combined)
        };

        // Stale answer: SLOT_ANSWER == q, but SLOT_REQUEST != q -> site_output must NOT be added.
        let stale = run_sited(q - flight, q);
        // Valid answer: both SLOT_REQUEST == q and SLOT_ANSWER == q -> site_output MUST be added.
        let matched = run_sited(q, q);

        for row in 0..m as usize {
            for col in 0..h as usize {
                let mut acc = 0.0f32;
                for choice in 0..k as usize {
                    let w = weights_vals[row * k as usize + choice];
                    let v = pub_vals[(row * k as usize + choice) * h as usize + col];
                    acc = w.mul_add(v, acc);
                }
                let without_site = base_vals[row * h as usize + col] + acc;
                let site_val = site_out_vals[(slot_idx * constants::VERIFY_ROWS as usize + row) * h as usize + col];
                let with_site = base_vals[row * h as usize + col] + (acc + site_val);

                let got_stale = stale[row * h as usize + col];
                assert!(
                    (got_stale - without_site).abs() <= 1e-5 * without_site.abs().max(1.0),
                    "stale SLOT_ANSWER must not add site_output at ({row}, {col}): got {got_stale}, expected {without_site}"
                );

                let got_matched = matched[row * h as usize + col];
                assert!(
                    (got_matched - with_site).abs() <= 1e-5 * with_site.abs().max(1.0),
                    "matching SLOT_REQUEST and SLOT_ANSWER must add site_output at ({row}, {col}): got {got_matched}, expected {with_site}"
                );
            }
        }
    }
}

#[test]
fn native_routed_expert_norm_gates_inactive_blocks() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let (blocks, tile, width, num_experts) = (4usize, 2usize, 512usize, 4usize);
        let act_dtype = DType::F32;
        let norm_dtype = DType::F32;
        let mut rows = pattern(blocks * tile * width, 131, 10.0);
        // Poison inactive blocks 2..4 with NaNs/sentinels while experts[2..4]
        // still hold stale valid expert IDs from a wider prior step.
        let active_elems = 2 * tile * width;
        for (i, v) in rows[active_elems..].iter_mut().enumerate() {
            *v = if i % 2 == 0 { f32::NAN } else { 1e30 };
        }
        let experts = [0i32, 2, 1, 3];
        let used = [2i32];
        let norm = pattern(num_experts * width, 137, 1.5);
        let epsilon = 1e-6f32;
        // Pre-fill `result` with a distinct non-zero sentinel pattern to prove
        // inactive blocks are left completely untouched.
        let sentinel: Vec<f32> = (0..blocks * tile * width)
            .map(|i| 17.25 + (i % 19) as f32 * 0.5)
            .collect();

        let expected = interpret(
            module,
            "routed_expert_norm",
            &[("A", act_dtype), ("NW", norm_dtype)],
            vec![
                floats(act_dtype, &[blocks, tile, width], &rows),
                ints(&[blocks], &experts),
                ints(&[1], &used),
                floats(norm_dtype, &[num_experts, width], &norm),
                ints(&[0, constants::MAP_WORDS as usize], &[]),
                ints(&[0], &[]),
                Input::F32(epsilon),
                floats(act_dtype, &[blocks, tile, width], &sentinel),
            ],
        );

        let kernel = declared::prepared(
            &device,
            &routed_expert_norm::native_entry_with(routed_expert_norm::Elements {
                A: element(act_dtype),
                NW: element(norm_dtype),
            }),
            &seismic::NativeSpecialization::new(),
        )
        .unwrap();
        let empty_map = i32_tensor(&device, &[0, constants::MAP_WORDS], &[]);
        let empty_step = i32_tensor(&device, &[0], &[]);
        let mut out = tensor(&device, act_dtype, &[blocks as u64, tile as u64, width as u64], &sentinel);
        kernel
            .call(&charges, routed_expert_norm::Args {
                rows: &tensor(&device, act_dtype, &[blocks as u64, tile as u64, width as u64], &rows),
                experts: &i32_tensor(&device, &[blocks as u64], &experts),
                used: &i32_tensor(&device, &[1], &used),
                norm: &tensor(&device, norm_dtype, &[num_experts as u64, width as u64], &norm),
                map: &empty_map,
                step: &empty_step,
                epsilon,
                result: &mut out,
            })
            .unwrap();
        let actual = read_floats(act_dtype, &out);
        assert_eq!(actual.len(), expected.len());
        // 1. Active blocks result[0..2] match portable reference.
        for idx in 0..active_elems {
            let a = actual[idx];
            let e = expected[idx];
            assert!(a.is_finite(), "{:?} active element {idx} is not finite: {a}", device.backend());
            let err = (f64::from(a) - e).abs();
            assert!(
                err <= 4e-6 * e.abs().max(1.0),
                "{:?} routed_expert_norm wide->short active [{idx}]: actual {a} vs expected {e}",
                device.backend()
            );
        }
        // 2. Inactive blocks result[2..4] still equal the exact pre-filled sentinel pattern
        //    (and match portable reference across the entire [B, T, H] buffer).
        for idx in active_elems..actual.len() {
            assert_eq!(
                actual[idx].to_bits(),
                sentinel[idx].to_bits(),
                "{:?} inactive element {idx} was modified: actual {} vs sentinel {}",
                device.backend(),
                actual[idx],
                sentinel[idx]
            );
            assert_eq!(
                expected[idx],
                f64::from(sentinel[idx]),
                "portable inactive element {idx} was modified"
            );
        }

        // Also verify `used = [0]` safely skips all blocks and preserves every sentinel
        // even when `experts` holds valid/stale IDs and `rows` is all NaN.
        let all_nan = vec![f32::NAN; blocks * tile * width];
        let zero_used = [0i32];
        let mut zero_out = tensor(&device, act_dtype, &[blocks as u64, tile as u64, width as u64], &sentinel);
        kernel
            .call(&charges, routed_expert_norm::Args {
                rows: &tensor(&device, act_dtype, &[blocks as u64, tile as u64, width as u64], &all_nan),
                experts: &i32_tensor(&device, &[blocks as u64], &experts),
                used: &i32_tensor(&device, &[1], &zero_used),
                norm: &tensor(&device, norm_dtype, &[num_experts as u64, width as u64], &norm),
                map: &empty_map,
                step: &empty_step,
                epsilon,
                result: &mut zero_out,
            })
            .unwrap();
        let zero_actual = read_floats(act_dtype, &zero_out);
        for (idx, (&a, &s)) in zero_actual.iter().zip(sentinel.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                s.to_bits(),
                "{:?} used=0 modified element {idx}: actual {a} vs sentinel {s}",
                device.backend()
            );
        }
    }
}

#[test]
fn native_routed_down_norm_combine_matches_portable_body() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for (m, k, width, num_experts, act_dtype, norm_dtype) in [
            (1usize, 8usize, 8192usize, 12usize, DType::BF16, DType::F32),
            (2, 4, 8192, 8, DType::F32, DType::BF16),
            // Non-multiple-of-4 width + both bf16.
            (2, 6, 515, 6, DType::BF16, DType::BF16),
            // Non-multiple-of-4 width + both f32.
            (1, 5, 1027, 5, DType::F32, DType::F32),
        ] {
            let base = pattern(m * width, 151, 2.0);
            let mut published = stored(act_dtype, &pattern(m * k * width, 157, 15.0));
            // Make one valid choice all-zero to exercise epsilon stability.
            published[..width].fill(0.0);
            let weights = pattern(m * k, 163, 1.0);
            let norm = stored(norm_dtype, &pattern(num_experts * width, 167, 2.0));
            // Include valid expert IDs plus out-of-range (< 0 and >= E) routes.
            let routes: Vec<i32> = (0..m * k)
                .map(|idx| match idx % k {
                    0 => 0,
                    c if c + 1 == k => -1,
                    c if c + 2 == k => num_experts as i32,
                    c => ((idx + c) % num_experts) as i32,
                })
                .collect();
            let epsilon = 1e-6f32;
            let expected = interpret(
                module,
                "routed_down_norm_combine",
                &[("A", act_dtype), ("NW", norm_dtype), ("R", DType::F32)],
                vec![
                    floats(DType::F32, &[m, width], &base),
                    floats(act_dtype, &[m, k, width], &published),
                    ints(&[m, k], &routes),
                    floats(DType::F32, &[m, k], &weights),
                    floats(norm_dtype, &[num_experts, width], &norm),
                    Input::F32(epsilon),
                ],
            );
            let kernel = declared::prepared(
                &device,
                &routed_down_norm_combine::native_entry_with(routed_down_norm_combine::Elements {
                    A: element(act_dtype),
                    NW: element(norm_dtype),
                    R: seismic::Element::f32(),
                }),
                &seismic::NativeSpecialization::new(),
            )
            .unwrap();
            let outcome = kernel
                .call(&charges, routed_down_norm_combine::Args {
                    base: &tensor(&device, DType::F32, &[m as u64, width as u64], &base),
                    published: &tensor(&device, act_dtype, &[m as u64, k as u64, width as u64], &published),
                    routes: &i32_tensor(&device, &[m as u64, k as u64], &routes),
                    weights: &tensor(&device, DType::F32, &[m as u64, k as u64], &weights),
                    norm: &tensor(&device, norm_dtype, &[num_experts as u64, width as u64], &norm),
                    epsilon,
                })
                .unwrap();
            let actual = read_floats(DType::F32, &outcome.value);
            assert_eq!(actual.len(), expected.len());
            let tol = match act_dtype {
                DType::F32 => 2e-5,
                DType::BF16 => 2e-2,
                DType::F16 => 2e-3,
                _ => unreachable!(),
            };
            for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                let err = (f64::from(a) - e).abs();
                assert!(
                    err <= tol * e.abs().max(1.0),
                    "{:?} routed_down_norm_combine M={m} K={k} H={width} A={act_dtype:?} NW={norm_dtype:?} [{idx}]: actual {a} vs expected {e}",
                    device.backend()
                );
            }
        }
    }
}

#[test]
fn native_routed_down_norm_combine_matches_unfused_a_rounding() {
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let (m, k, width, num_experts) = (1usize, 8usize, 260usize, 8usize);
        let epsilon = 1e-6f32;
        let base = vec![0.0f32; m * width];
        let routes: Vec<i32> = (0..k as i32).collect();
        let weights = vec![1.0f32; m * k];
        // Unit-RMS published rows (exact in BF16 and F16) so `inv_rms` is identical
        // between unfused `routed_expert_norm` and fused `routed_down_norm_combine`.
        let published = vec![1.0f32; m * k * width];
        let used = [k as i32];

        for (act_dtype, ulp_at_one) in [(DType::BF16, 1.0f32 / 128.0), (DType::F16, 1.0f32 / 1024.0)] {
            // Bias every norm weight just below half an ULP above 1.0 so F32-weighted
            // accumulation drifts by ~3.6 ULPs of `A` across K=8 choices, whereas
            // rounding each normalized choice to `A` rounds down to 1.0.
            let norm: Vec<f32> = (0..num_experts * width)
                .map(|idx| 1.0 + (0.45 + ((idx % 5) as f32) * 0.005) * ulp_at_one)
                .collect();

            let fused = declared::prepared(
                &device,
                &routed_down_norm_combine::native_entry_with(routed_down_norm_combine::Elements {
                    A: element(act_dtype),
                    NW: seismic::Element::f32(),
                    R: seismic::Element::f32(),
                }),
                &seismic::NativeSpecialization::new(),
            )
            .unwrap();
            let expert_norm = declared::prepared(
                &device,
                &routed_expert_norm::native_entry_with(routed_expert_norm::Elements {
                    A: element(act_dtype),
                    NW: seismic::Element::f32(),
                }),
                &seismic::NativeSpecialization::new(),
            )
            .unwrap();

            let fused_out = fused
                .call(&charges, routed_down_norm_combine::Args {
                    base: &tensor(&device, DType::F32, &[m as u64, width as u64], &base),
                    published: &tensor(&device, act_dtype, &[m as u64, k as u64, width as u64], &published),
                    routes: &i32_tensor(&device, &[m as u64, k as u64], &routes),
                    weights: &tensor(&device, DType::F32, &[m as u64, k as u64], &weights),
                    norm: &tensor(&device, DType::F32, &[num_experts as u64, width as u64], &norm),
                    epsilon,
                })
                .unwrap();
            let fused_vals = read_floats(DType::F32, &fused_out.value);

            let empty_map = i32_tensor(&device, &[0, constants::MAP_WORDS], &[]);
            let empty_step = i32_tensor(&device, &[0], &[]);
            let mut normed_t = seismic::Tensor::zeros(&charges, element(act_dtype), &[k as u64, 1, width as u64]).unwrap();
            expert_norm
                .call(&charges, routed_expert_norm::Args {
                    rows: &tensor(&device, act_dtype, &[k as u64, 1, width as u64], &published),
                    experts: &i32_tensor(&device, &[k as u64], &routes),
                    used: &i32_tensor(&device, &[1], &used),
                    norm: &tensor(&device, DType::F32, &[num_experts as u64, width as u64], &norm),
                    map: &empty_map,
                    step: &empty_step,
                    epsilon,
                    result: &mut normed_t,
                })
                .unwrap();
            let normed_vals = read_floats(act_dtype, &normed_t);

            let inv = 1.0f32 / (1.0f32 + epsilon).sqrt();
            for col in 0..width {
                let mut unfused_acc = 0.0f32;
                let mut unrounded_f32_acc = 0.0f32;
                for choice in 0..k {
                    let w = weights[choice];
                    unfused_acc = w.mul_add(normed_vals[choice * width + col], unfused_acc);
                    unrounded_f32_acc = w.mul_add(published[choice * width + col] * inv * norm[choice * width + col], unrounded_f32_acc);
                }
                let unfused = base[col] + unfused_acc;
                let unrounded = base[col] + unrounded_f32_acc;
                // Confirm the test discriminates A-rounding from unrounded F32 by > 1 ULP of A.
                assert!(
                    (unrounded - unfused).abs() > ulp_at_one,
                    "adversarial inputs must separate unrounded ({unrounded}) from A-rounded ({unfused}) by > 1 ULP ({ulp_at_one})"
                );
                assert_eq!(
                    fused_vals[col].to_bits(),
                    unfused.to_bits(),
                    "{:?} routed_down_norm_combine A={act_dtype:?} col={col}: fused {} != unfused {} (unrounded={unrounded})",
                    device.backend(),
                    fused_vals[col],
                    unfused
                );
            }
        }
    }
}

#[test]
fn native_routed_up_part_matches_portable_body() {
    let module = crate::common::kernels();
    let bf16 = seismic::Element::bf16();
    let f32_el = seismic::Element::f32();
    for device in devices() {
        if device.backend() == seismic::BackendName::Cpu {
            continue;
        }
        let charges = seismic::Charges::tally(&device);
        let (h, e, k, f, tr, flight) = (256u64, 4u64, 4u64, 128u64, 2u64, 2u64);
        let spec = seismic::NativeSpecialization::new()
            .with_static("H", h)
            .with_static("K", k)
            .with_static("F", f)
            .with_static("US", 0);
        let kernel = declared::prepared(
            &device,
            &routed_up_part::native_entry_with(routed_up_part::Elements { A: bf16, EUW: bf16 }),
            &spec,
        )
        .unwrap();

        let expert_up_vals = stored(DType::BF16, &pattern((e * f * h) as usize, 173, 0.25));
        let tier_up_vals = stored(DType::BF16, &pattern((tr * f * h) as usize, 179, 0.25));
        let expert_up = tensor(&device, DType::BF16, &[e, f, h], &expert_up_vals);
        let tier_up = tensor(&device, DType::BF16, &[tr, f, h], &tier_up_vals);
        let up_scale = seismic::Tensor::zeros(&charges, f32_el, &[0]).unwrap();

        for m in [1u64, 2u64] {
            let choices = (m * k) as usize;
            let p_dim = choices as u64;
            let routing_w = constants::ROUTING_WORDS(p_dim) as usize;
            let sequence = 3u64;
            let slot = (sequence % flight) as usize;
            let step_vals = magnitude_kernels::step_words(sequence, 0);

            let normalized_vals = stored(DType::BF16, &pattern((m * h) as usize, 181 + m as u32, 1.0));
            let normalized = tensor(&device, DType::BF16, &[m, h], &normalized_vals);
            // Routes with some shared experts across rows when m == 2.
            let routes_vals: Vec<i32> = (0..choices).map(|c| (c % e as usize) as i32).collect();
            let routes = i32_tensor(&device, &[m, k], &routes_vals);

            // Mix of bank hits (>= 0), tier records (-2, -3), and absent (-1).
            let records: Vec<i32> = (0..choices)
                .map(|c| match c % 4 {
                    0 => routes_vals[c],
                    1 => -2,
                    2 => -3,
                    _ => -1,
                })
                .collect();
            // In `routing`, mark choices with c % 2 == 1 as left-absent (-1) and others as bank hits.
            let mut ring = vec![0i32; flight as usize * routing_w];
            for c in 0..choices {
                let initial = if c % 2 == 1 { -1 } else { records[c] };
                ring[slot * routing_w + constants::ROUTING_SOURCE(p_dim, c as u64) as usize] = initial;
            }
            let sites = vec![-1i32; choices];
            let sources_vals = magnitude_kernels::source_words(&records, &sites);
            let sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m, k], &sources_vals);
            let routing = i32_tensor(&device, &[flight, routing_w as u64], &ring);
            let step = i32_tensor(&device, &[constants::STEP_WORDS], &step_vals);

            let sentinel = 0.375f32;
            let init_product = vec![sentinel; (m * k * f) as usize];

            for late in [0i32, 1, 2, 3] {
                let expected = interpret(
                    module,
                    "routed_up_part",
                    &[("A", DType::BF16), ("EUW", DType::BF16)],
                    vec![
                        floats(DType::BF16, &[m as usize, h as usize], &normalized_vals),
                        ints(&[m as usize, k as usize], &routes_vals),
                        ints(&[constants::SOURCE_ROWS as usize, m as usize, k as usize], &sources_vals),
                        floats(DType::BF16, &[e as usize, f as usize, h as usize], &expert_up_vals),
                        floats(DType::BF16, &[tr as usize, f as usize, h as usize], &tier_up_vals),
                        floats(DType::F32, &[0], &[]),
                        Input::I32(2), // ReLU^2
                        ints(&[flight as usize, routing_w], &ring),
                        ints(&[constants::STEP_WORDS as usize], &step_vals),
                        Input::I32(late),
                        floats(DType::BF16, &[m as usize, k as usize, f as usize], &init_product),
                    ],
                );
                let mut product = tensor(&device, DType::BF16, &[m, k, f], &init_product);
                kernel
                    .call(&charges, routed_up_part::Args {
                        normalized: &normalized,
                        routes: &routes,
                        sources: &sources,
                        expert_up: &expert_up,
                        tier_up: &tier_up,
                        up_scale: &up_scale,
                        activation: 2,
                        routing: &routing,
                        step: &step,
                        late,
                        product: &mut product,
                    })
                    .unwrap();
                let actual = read_floats(DType::BF16, &product);
                assert_eq!(actual.len(), expected.len());
                for (idx, (&a, &ex)) in actual.iter().zip(expected.iter()).enumerate() {
                    let err = (f64::from(a) - ex).abs();
                    assert!(
                        err <= 2e-2 * ex.abs().max(1.0),
                        "{:?} routed_up_part M={m} late={late} [{idx}]: actual {a} vs expected {ex}",
                        device.backend()
                    );
                }
            }
        }
    }
}

/// Multi-window streamed `routed_expert_norm`: when mapped (`X = E`, `QS = STEP_WORDS`),
/// blocks whose expert is absent from the active window (`held(map, e, step) == -1`)
/// must be skipped without reading `rows` (even when `rows` holds NaNs from an
/// uninitialized per-window local) and must leave `result` untouched so earlier
/// windows' outputs survive intact.
#[test]
fn native_routed_expert_norm_skips_inactive_window_blocks() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let (blocks, tile, width, num_experts) = (6usize, 2usize, 512usize, 8usize);
        let act_dtype = DType::BF16;
        let norm_dtype = DType::F32;
        let mut rows = stored(act_dtype, &pattern(blocks * tile * width, 211, 8.0));
        let norm = stored(norm_dtype, &pattern(num_experts * width, 223, 1.5));
        // Experts 0, 3, 7 are active in this window (bank record 2, scratch slot -2, scratch slot -3);
        // experts 1, 2, 4, 5, 6 belong to another window (absent -> -1).
        let experts: Vec<i32> = vec![0, 1, 3, 5, 7, 2];
        let active_blocks = [true, false, true, false, true, false];
        for (b, &is_active) in active_blocks.iter().enumerate() {
            if !is_active {
                let start = b * tile * width;
                rows[start..start + tile * width].fill(f32::NAN);
            }
        }
        let seq = 5u64;
        let mut step_vals = vec![0i32; constants::STEP_WORDS as usize];
        step_vals[constants::STEP_LOW as usize] = seq as i32;
        step_vals[constants::STEP_HIGH as usize] = (seq >> 32) as i32;
        let map_w = constants::MAP_WORDS as usize;
        let mut map_vals = vec![0i32; num_experts * map_w];
        for expert in 0..num_experts {
            map_vals[expert * map_w + constants::MAP_RECORD as usize] = -1;
        }
        let mut set_entry = |expert: usize, slot: i32, from: u64, until: u64| {
            let base = expert * map_w;
            map_vals[base + constants::MAP_FROM as usize] = from as i32;
            map_vals[base + constants::MAP_FROM as usize + 1] = (from >> 32) as i32;
            map_vals[base + constants::MAP_UNTIL as usize] = until as i32;
            map_vals[base + constants::MAP_UNTIL as usize + 1] = (until >> 32) as i32;
            map_vals[base + constants::MAP_RECORD as usize] = slot;
        };
        set_entry(0, 2, 0, u64::MAX);     // bank record 2, always valid
        set_entry(3, -2, 0, seq + 1);     // scratch slot 0, valid at seq (< seq + 1)
        set_entry(7, -3, seq, u64::MAX);  // scratch slot 1, valid from seq onward
        set_entry(5, 4, 0, seq);          // expired bank record (seq >= until) -> held() == -1
        // experts 1, 2, 4, 6 stay record = -1 (absent)

        let used = [blocks as i32];
        let epsilon = 1e-6f32;
        let sentinel: Vec<f32> = (0..blocks * tile * width)
            .map(|i| registry::bf16_round(11.5 + (i % 13) as f32 * 0.25))
            .collect();

        let expected = interpret(
            module,
            "routed_expert_norm",
            &[("A", act_dtype), ("NW", norm_dtype)],
            vec![
                floats(act_dtype, &[blocks, tile, width], &rows),
                ints(&[blocks], &experts),
                ints(&[1], &used),
                floats(norm_dtype, &[num_experts, width], &norm),
                ints(&[num_experts, map_w], &map_vals),
                ints(&[constants::STEP_WORDS as usize], &step_vals),
                Input::F32(epsilon),
                floats(act_dtype, &[blocks, tile, width], &sentinel),
            ],
        );

        let kernel = declared::prepared(
            &device,
            &routed_expert_norm::native_entry_with(routed_expert_norm::Elements {
                A: element(act_dtype),
                NW: element(norm_dtype),
            }),
            &seismic::NativeSpecialization::new(),
        )
        .unwrap();
        let mut out = tensor(&device, act_dtype, &[blocks as u64, tile as u64, width as u64], &sentinel);
        kernel
            .call(&charges, routed_expert_norm::Args {
                rows: &tensor(&device, act_dtype, &[blocks as u64, tile as u64, width as u64], &rows),
                experts: &i32_tensor(&device, &[blocks as u64], &experts),
                used: &i32_tensor(&device, &[1], &used),
                norm: &tensor(&device, norm_dtype, &[num_experts as u64, width as u64], &norm),
                map: &i32_tensor(&device, &[num_experts as u64, constants::MAP_WORDS], &map_vals),
                step: &i32_tensor(&device, &[constants::STEP_WORDS], &step_vals),
                epsilon,
                result: &mut out,
            })
            .unwrap();

        let actual = read_floats(act_dtype, &out);
        assert_eq!(actual.len(), expected.len());
        for (b, &is_active) in active_blocks.iter().enumerate() {
            let start = b * tile * width;
            for offset in 0..tile * width {
                let idx = start + offset;
                if is_active {
                    assert!(actual[idx].is_finite(), "{:?} active block {b}[{offset}] non-finite", device.backend());
                    let err = (f64::from(actual[idx]) - expected[idx]).abs();
                    assert!(
                        err <= 1e-2 * expected[idx].abs().max(1.0),
                        "{:?} active block {b}[{offset}]: actual {} vs expected {}",
                        device.backend(),
                        actual[idx],
                        expected[idx]
                    );
                } else {
                    assert_eq!(
                        actual[idx].to_bits(),
                        sentinel[idx].to_bits(),
                        "{:?} inactive window block {b}[{offset}] clobbered: actual {} vs sentinel {}",
                        device.backend(),
                        actual[idx],
                        sentinel[idx]
                    );
                }
            }
        }
    }
}

/// Issue #606 regression test: `routed_experts_up` with `mxfp4g32` weights and
/// `ReluSquared` activation where intermediate activations exceed `127 * 65520`
/// (~8.32e6, overflowing FP16 INT8 activation scales on Metal 4 NAX). Must stay
/// 100% finite and match the reference across all active backends.
#[test]
fn native_routed_experts_up_mxfp4_relu_squared_large_activation_stays_finite() {
    use magnitude_kernels::{routed_experts_up, routed_group};

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let (m, h, f, e, k, tile) = (64u64, 256u64, 256u64, 4u64, 2u64, 32u64);
        let blocks = (m * k + e * (tile - 1)) / tile;
        let bf16 = seismic::Element::bf16();
        let is_cpu = device.backend() == seismic::BackendName::Cpu;
        let layout = device.backend().resident_layout();
        let packet_id = registry::storage("mxfp4g32", registry::Layout::Packet).expect("mxfp4g32 packet");
        let registry::RepresentationKind::Packed(packet_layout) = &registry::representation_info(packet_id).kind
        else {
            panic!("mxfp4g32 packet layout");
        };
        let rows_id = registry::storage("mxfp4g32", layout).expect("mxfp4g32 resident");
        let mxfp4 = seismic::Element::named(registry::representation_info(rows_id).name).expect("mxfp4g32 element");

        let mut group_spec = seismic::NativeSpecialization::new();
        let mut up_spec = seismic::NativeSpecialization::new();
        if !is_cpu {
            group_spec = group_spec.with_static("E", e).with_static("K", k).with_static("T", tile);
            up_spec = up_spec
                .with_static("H", h)
                .with_static("F", f)
                .with_static("T", tile)
                .with_static("US", 0)
                .with_static("UR", 0)
                .with_static("DS", 0)
                .with_static("DR", 0)
                .with_static("CD", 1)
                .with_static("RHT", 0);
        }

        let group_kernel = declared::prepared(&device, &routed_group::native_entry(), &group_spec).unwrap();
        let up_entry = routed_experts_up::native_entry_with(routed_experts_up::Elements {
            A: bf16,
            EUW: mxfp4,
            EDW: mxfp4,
        });
        let up_kernel = declared::prepared(&device, &up_entry, &up_spec).unwrap();

        // Build deterministic MXFP4 tensors: high scale (E8M0=137 -> 2^10) on `expert_up`
        // so `up_proj(x)` easily exceeds 4,000 and `ReluSquared(up_proj(x))` exceeds 1.6e7
        // (well above `127 * 65520 = 8.32e6`); small scale (E8M0=117 -> 2^-10) on `expert_down`
        // so the final BF16 output stays comfortably in range.
        let make_mxfp4 = |rows_e: u64, out_d: u64, in_d: u64, e8m0: u8, seed: u64| -> seismic::Tensor {
            let shape = [rows_e, out_d, in_d];
            let packets = (rows_e * out_d * in_d / u64::from(packet_layout.group)) as usize;
            let psize = packet_layout.packet_size as usize;
            let mut raw = vec![0u8; packets * psize];
            let mut s = seed;
            for pkt in raw.chunks_exact_mut(psize) {
                for plane in &packet_layout.planes {
                    let start = plane.offset as usize;
                    let end = start + plane.bytes_per_group as usize;
                    if plane.name == "block_scale" {
                        pkt[start..end].fill(e8m0);
                    } else {
                        for b in &mut pkt[start..end] {
                            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                            *b = (s >> 56) as u8;
                        }
                    }
                }
            }
            let placed = match &registry::representation_info(rows_id).kind {
                registry::RepresentationKind::PackedRows(rows) => rows.place(&shape, &raw),
                registry::RepresentationKind::Packed(_) => raw,
                other => panic!("unexpected mxfp4g32 kind {other:?}"),
            };
            seismic::Tensor::from_host(&charges, mxfp4, &shape, &placed).unwrap()
        };

        let normalized_vals = stored(DType::BF16, &pattern((m * h) as usize, 606, 2.0));
        let normalized = tensor(&device, DType::BF16, &[m, h], &normalized_vals);
        let routes_vals: Vec<i32> = (0..m * k).map(|i| ((i * 3 + 1) % e) as i32).collect();
        let routes = i32_tensor(&device, &[m, k], &routes_vals);
        let first = i32_tensor(&device, &[1], &[0]);
        let rows_t = i32_tensor(&device, &[1], &[m as i32]);
        let mut counts = i32_tensor(&device, &[e], &vec![0i32; e as usize]);
        let mut order = i32_tensor(&device, &[blocks, tile], &vec![-1i32; (blocks * tile) as usize]);
        let mut inverse = i32_tensor(&device, &[m, k], &vec![-1i32; (m * k) as usize]);
        let mut block_experts = i32_tensor(&device, &[blocks], &vec![0i32; blocks as usize]);
        let mut used = i32_tensor(&device, &[1], &[0]);

        group_kernel
            .call(&charges, routed_group::Args {
                first: &first,
                rows: &rows_t,
                routes: &routes,
                counts: &mut counts,
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut block_experts,
                used: &mut used,
            })
            .unwrap();

        let expert_up = make_mxfp4(e, f, h, 137, 0x606_0001);
        let expert_down = make_mxfp4(e, h, f, 117, 0x606_0002);
        let empty_map = i32_tensor(&device, &[0, constants::MAP_WORDS], &[]);
        let empty_step = i32_tensor(&device, &[0], &[]);
        let up_scale = tensor(&device, DType::F32, &[0, 0], &[]);
        let down_scale = tensor(&device, DType::F32, &[0, 0], &[]);
        let chunk_div = i32_tensor(&device, &[0, 1], &[]);
        let rht = i32_tensor(&device, &[0, 0], &[]);

        let out = up_kernel
            .call(&charges, routed_experts_up::Args {
                first: &first,
                rows: &rows_t,
                normalized: &normalized,
                order: &order,
                blocks: &block_experts,
                used: &used,
                expert_up: &expert_up,
                expert_down: &expert_down,
                map: &empty_map,
                step: &empty_step,
                records_up: &expert_up,
                records_down: &expert_down,
                up_scale: &up_scale,
                down_scale: &down_scale,
                activation: 2, // ReluSquared
                chunk_div: &chunk_div,
                rht: &rht,
                rht_seed: 0,
                rht_layer: 0,
            })
            .unwrap()
            .value;

        let used_blocks = used
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .next()
            .unwrap() as usize;
        let order_vals: Vec<i32> = order
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let actual = read_floats(DType::BF16, &out);
        let mut live_checked = 0usize;
        let mut max_abs = 0.0f32;
        for b in 0..used_blocks {
            for t in 0..tile as usize {
                if order_vals[b * tile as usize + t] < 0 {
                    continue;
                }
                live_checked += 1;
                let base = (b * tile as usize + t) * h as usize;
                for col in 0..h as usize {
                    let v = actual[base + col];
                    assert!(
                        v.is_finite(),
                        "{:?} routed_experts_up mxfp4g32 ReluSquared overflow produced non-finite {v} at block={b} row={t} col={col}",
                        device.backend()
                    );
                    max_abs = max_abs.max(v.abs());
                }
            }
        }
        assert!(live_checked == (m * k) as usize, "expected all {} live rows checked, got {live_checked}", m * k);
        assert!(max_abs > 1.0, "{:?} expected non-trivial output magnitude, got max_abs={max_abs}", device.backend());
    }
}
