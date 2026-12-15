//! Expert ownership from global route IDs through local projections and
//! grouped output. An unowned choice contributes exactly zero on this rank.

#[path = "common/formation.rs"]
mod formation;
#[path = "common/grouped.rs"]
mod grouped;
#[path = "common/tensors.rs"]
mod tensors;

use magnitude_kernels::entries::{
    routed_combine, routed_gate_up, routed_group, routed_group_sources, routed_own_routes, routed_own_sources,
    routed_scatter, routed_up,
};
use seismic::{kernel::CertifiedTensor, DType::BF16, Device, Element, PrecisionContract::Exact, Tensor};
use seismic_native_tests::every_device;
use tensors::{f32_tensor, i32_tensor, read_f32, read_floats, read_i32, read_u32, tensor, u32_tensor};

fn own_sources(device: &Device, routes: &Tensor, e: u64, start: u32, r: u64) -> (Tensor, Tensor) {
    let shape = routes.extents();
    let n = shape.iter().product::<u64>() as usize;
    let mut local = u32_tensor(device, shape, &vec![99; n]);
    let mut sources = i32_tensor(device, shape, &vec![99; n]);
    device
        .prepare_kernel::<routed_own_sources::Entry>(&routed_own_sources::Spec { precision: Exact })
        .unwrap()
        .dispatch_with_dims(
            &routed_own_sources::Args {
                routes: CertifiedTensor::host(routes),
                e_start: start,
                local: &mut local,
                sources: &mut sources,
            },
            &Default::default(),
            &[("E", e), ("R", r)],
        )
        .unwrap();
    (local, sources)
}

#[test]
fn own_routes_and_sources() {
    // Check both ends of a middle rank's half-open interval, including the
    // first expert of the next rank and repeated selections of this rank.
    let global = [0, 3, 5, 7, 2, 4, 6, 1, 4, 5, 7, 8];
    let rebased = [-1, -1, 1, 3, -1, 0, 2, -1, 0, 1, 3, -1];
    let retained = [-1, -1, 5, 7, -1, 4, 6, -1, 4, 5, 7, -1];

    for device in &every_device() {
        let routes = u32_tensor(device, &[3, 4], &global);
        let mut owned = i32_tensor(device, &[3, 4], &[99; 12]);
        for (rebase, records, expected) in [(true, 4, rebased), (false, 10, retained)] {
            device
                .prepare_kernel::<routed_own_routes::Entry>(&routed_own_routes::Spec {
                    rebase,
                    precision: Exact,
                })
                .unwrap()
                .dispatch_with_dims(
                    &routed_own_routes::Args {
                        routes: CertifiedTensor::host(&routes),
                        e_start: 4,
                        e_end: 8,
                        owned: &mut owned,
                    },
                    &Default::default(),
                    &[("E", 10), ("R", records)],
                )
                .unwrap();
            assert_eq!(read_i32(&owned), expected);
        }

        let (local, sources) = own_sources(device, &routes, 10, 4, 4);
        assert_eq!(read_i32(&sources), rebased);
        assert_eq!(read_u32(&local), rebased.map(|id| id.max(0) as u32));
        assert_eq!(read_u32(&routes), global);

        // A streamed group preserves global IDs for both tiers. Unselected
        // experts must lose their stale placement, even on an empty rank.
        for (slots, expected, expected_placement) in [
            (
                rebased.map(|id| if id == 1 { -3 } else { id }),
                retained,
                [-1, -1, -1, -1, 0, -3, 2, 3, -1, -1],
            ),
            ([-1; 12], [-1; 12], [-1; 10]),
        ] {
            let mut owned = i32_tensor(device, &[3, 4], &[99; 12]);
            let mut placement = i32_tensor(device, &[10], &[99; 10]);
            let slots = i32_tensor(device, &[3, 4], &slots);
            device
                .prepare_kernel::<routed_group_sources::Entry>(&routed_group_sources::Spec { precision: Exact })
                .unwrap()
                .dispatch_with_dims(
                    &routed_group_sources::Args {
                        routes: CertifiedTensor::host(&routes),
                        sources: CertifiedTensor::host(&slots),
                        owned: &mut owned,
                        placement: &mut placement,
                    },
                    &Default::default(),
                    &[("R", 4), ("TR", 2)],
                )
                .unwrap();
            assert_eq!(read_i32(&owned), expected);
            assert_eq!(read_i32(&placement), expected_placement);
        }
    }
}

#[test]
fn group_negative_routes_and_empty_rank() {
    for device in &every_device() {
        for routes in [[-1, 2, -1, 0, 5, -1, 2, -1, -1, -1, -1, -1, 0, 5, -1, 7], [-1; 16]] {
            let tables = grouped::run(device, &routes, 4, 8, 32, 9, 0..4).unwrap();
            let mut counts = [0u32; 8];
            for (slot, &id) in routes.iter().enumerate() {
                let inverse = tables.inverse[slot];
                if id == -1 {
                    assert_eq!(inverse, -1);
                } else {
                    counts[id as usize] += 1;
                    let position = usize::try_from(inverse).unwrap();
                    assert!(position < tables.used as usize * 32);
                    assert_eq!(tables.blocks[position / 32], id as u32);
                    assert_eq!(tables.order[position], (slot / 4) as i32);
                }
            }
            assert_eq!(tables.counts, counts);
            assert_eq!(
                tables.used,
                counts.into_iter().map(|count| count.div_ceil(32)).sum::<u32>()
            );
        }
    }
}

fn scatter_spec() -> routed_scatter::Spec {
    routed_scatter::Spec {
        a: Element::bf16(),
        r: Element::f32(),
        precision: Exact,
    }
}

fn combine_spec() -> routed_combine::Spec {
    let a = Element::bf16();
    routed_combine::Spec {
        a,
        sgw: a,
        suw: a,
        sdw: a,
        has_inject: false,
        precision: Exact,
    }
}

#[test]
fn metal_routed_expansion_prepares_calibrated_rows_once() {
    use magnitude_kernels::entries::routed_expand;
    use seismic::kernel::KernelEntry;
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module};
    use seismic_loop_ir::compute::{lift::lift_monomorphized_entry, Statement};

    let backend = seismic::BackendName::Metal;
    let target = formation::floor(backend);
    let weight = |name| Element::stored(name, backend.resident_layout()).unwrap();
    let source = routed_expand::Entry::SOURCE_MODULE;
    let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
    for (gate, up) in [
        ("nvfp4g16", "nvfp4g16"),
        ("nvfp4g16a4", "nvfp4g16a4"),
        ("nvfp4g16a4", "nvfp4g16"),
    ] {
        let spec = routed_expand::Spec {
            a: Element::bf16(),
            egw: weight(gate),
            euw: weight(up),
            sgw: weight("q8g32s"),
            suw: weight("q8g32s"),
            has_gate_scale: false,
            has_up_scale: false,
            precision: Exact,
        };
        let mono = monomorphize_entry(
            &checked, routed_expand::Entry::ENTRY_NAME, routed_expand::Entry::encode_spec(&spec), Exact,
        ).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        let mut inputs = Vec::new();
        for (_, stmt) in &lifted.program.body.stmts {
            if let Statement::ParFor { body, .. } = stmt {
                for (_, inner) in &body.stmts {
                    if let Statement::Contract(contract) = inner {
                        inputs.push(&contract.lhs);
                    }
                }
            }
        }
        let [g, u, shared_g, shared_u] = inputs.as_slice() else {
            panic!("expected a gate and up projection in each branch");
        };
        assert_eq!(g.tensor == u.tensor, gate == up);
        assert_eq!(shared_g.tensor, shared_u.tensor);
        for (input, repr) in [(g, gate), (u, up)] {
            let plain = repr == "nvfp4g16";
            assert_eq!(input.tensor == shared_g.tensor, plain);
            assert_eq!(input.use_repr, if plain { Element::bf16() } else { Element::f32() }.id());
        }
        formation::prepare::<routed_expand::Entry>(&target, &spec);
    }
}

// Match the packed expert fixture's resident shared projections. A present
// slot is below B*T, so its quotient and remainder cannot divide by zero.
// Empty tables admit no present slot, and need no unconditional T > 0.
#[test]
fn metal_routed_combine_proves_tile_width_for_present_slots() {
    let backend = seismic::BackendName::Metal;
    let target = formation::floor(backend);
    let shared = Element::stored("q8g32s", backend.resident_layout()).unwrap();
    let spec = routed_combine::Spec {
        sgw: shared,
        suw: shared,
        sdw: shared,
        ..combine_spec()
    };
    for program in [
        formation::prepare::<routed_combine::Entry>(&target, &spec),
        formation::prepare::<routed_scatter::Entry>(&target, &scatter_spec()),
    ] {
        for node in program.artifact().step_graph().nodes() {
            if let seismic_schedule::StepNode::Kernel(kernel) = node {
                assert!(!kernel.has_checks(), "unexpected verdict for {}", program.entry_name());
            }
        }
    }
}

// The shared branch is zero. All inputs are small binary fractions so the
// reference sum is exactly representable regardless of the reduction order.
fn check_selected(inverse: &[i32], k: usize, h: usize, s: usize, blocks: usize, used: usize) {
    let m = inverse.len() / k;
    let expert: Vec<_> = (0..blocks * 32 * h)
        .map(|i| {
            if i < used * 32 * h {
                ((i % 23) as f32 - 11.0) / 16.0
            } else {
                f32::NAN
            }
        })
        .collect();
    let base: Vec<_> = (0..m * h).map(|i| (i % 13) as f32 / 8.0).collect();
    let weights: Vec<_> = (0..m * k).map(|i| (1 + i % 9) as f32 / 32.0).collect();
    let mut expected = base.clone();
    for (slot, &pos) in inverse.iter().enumerate() {
        if (0..(used * 32) as i32).contains(&pos) {
            for col in 0..h {
                expected[(slot / k) * h + col] += weights[slot] * expert[pos as usize * h + col];
            }
        }
    }

    for device in &every_device() {
        let (m, k, h, s) = (m as u64, k as u64, h as u64, s as u64);
        let expert_output = tensor(device, BF16, &[blocks as u64, 32, h], &expert);
        let inverse = i32_tensor(device, &[m, k], inverse);
        let weights = f32_tensor(device, &[m, k], &weights);
        let used = u32_tensor(device, &[1], &[used as u32]);
        let poison = vec![f32::NAN; base.len()];
        let mut scattered = f32_tensor(device, &[m, h], &poison);
        device
            .prepare_kernel::<routed_scatter::Entry>(&scatter_spec())
            .unwrap()
            .dispatch_in_place(&routed_scatter::Args {
                base: &f32_tensor(device, &[m, h], &base),
                expert_output: &expert_output,
                inverse: CertifiedTensor::host(&inverse),
                used: &used,
                weights: &weights,
                out: &mut scattered,
            })
            .unwrap();
        assert_eq!(read_f32(&scattered), expected, "{:?} scatter", device.backend());

        let zeros = vec![0.; (s * h) as usize];
        let mut combined = f32_tensor(device, &[m, 1, h], &poison);
        device
            .prepare_kernel::<routed_combine::Entry>(&combine_spec())
            .unwrap()
            .dispatch_in_place(&routed_combine::Args {
                residual: &f32_tensor(device, &[m, 1, h], &base),
                inject: None,
                expert_output: &expert_output,
                inverse: CertifiedTensor::host(&inverse),
                used: &used,
                scores: &weights,
                normalized: &tensor(device, BF16, &[m, h], &vec![0.; base.len()]),
                coefficient: &f32_tensor(device, &[m], &vec![1.; m as usize]),
                shared_gate: &tensor(device, BF16, &[s, h], &zeros),
                shared_up: &tensor(device, BF16, &[s, h], &zeros),
                shared_down: &tensor(device, BF16, &[h, s], &zeros),
                out: &mut combined,
            })
            .unwrap();
        assert_eq!(read_f32(&combined), expected, "{:?} combine", device.backend());
    }
}

#[test]
fn scatter_and_combine_negative_inverse() {
    // Slot 32 is a valid index in the allocation, but outside the live prefix.
    check_selected(&[0, -1, 5, 32, -1, -1, -1, -1, 1, 2, 3, 4], 4, 64, 64, 2, 1);
}

/// Full and partial column tiles in the CUDA coalesced prefill drain.
/// Alternate empty, sparse, final-only and fully populated rows.
#[test]
fn combine_negative_inverse_coalesced_drain() {
    let inverse: Vec<_> = (0..64 * 8)
        .map(|slot| {
            let (row, choice) = (slot / 8, slot % 8);
            match row % 4 {
                1 if (row + choice) % 2 == 0 => slot % 128,
                2 if choice == 7 => row * 7 % 128,
                3 => (row * 3 + choice * 5) % 128,
                _ => -1,
            }
        })
        .collect();
    check_selected(&inverse, 8, 192, 256, 4, 4);
}

fn gate_up_spec() -> routed_gate_up::Spec {
    let a = Element::bf16();
    routed_gate_up::Spec {
        act: routed_gate_up::GluActivation::Relu,
        glu_limit: None,
        gate_cap: None,
        up_cap: None,
        a,
        egw: a,
        euw: a,
        has_tier_gate: false,
        has_tier_up: false,
        has_gate_scale: true,
        has_up_scale: true,
        precision: Exact,
    }
}

fn up_spec() -> routed_up::Spec {
    let a = Element::bf16();
    routed_up::Spec {
        act: routed_up::UpActivation::Relu2,
        a,
        euw: a,
        has_tier_up: false,
        has_up_scale: true,
        precision: Exact,
    }
}

#[test]
fn gate_up_and_up_unowned_with_scales() {
    for device in &every_device() {
        let routes = u32_tensor(device, &[1, 3], &[3, 5, 4]);
        let (local, sources) = own_sources(device, &routes, 8, 4, 2);
        let normalized = tensor(device, BF16, &[1, 64], &[1.; 64]);
        // Local records 0 and 1 produce 16 and 32 before applying scales.
        let mut weights = vec![0.25; 2 * 64 * 64];
        weights[64 * 64..].fill(0.5);
        let weights = tensor(device, BF16, &[2, 64, 64], &weights);
        let gate_scale = f32_tensor(device, &[2], &[1.5, 0.5]);
        let up_scale = f32_tensor(device, &[2], &[0.25, 2.0]);
        let poison = || tensor(device, BF16, &[1, 3, 64], &[f32::NAN; 192]);
        let mut gated = poison();
        device
            .prepare_kernel::<routed_gate_up::Entry>(&gate_up_spec())
            .unwrap()
            .dispatch_with_dims(
                &routed_gate_up::Args {
                    normalized: &normalized,
                    routes: CertifiedTensor::host(&local),
                    sources: CertifiedTensor::host(&sources),
                    expert_gate: &weights,
                    expert_up: &weights,
                    tier_gate: None,
                    tier_up: None,
                    gate_scale: Some(&gate_scale),
                    up_scale: Some(&up_scale),
                    product: &mut gated,
                },
                &Default::default(),
                &[("TR", 0)],
            )
            .unwrap();
        let mut up = poison();
        device
            .prepare_kernel::<routed_up::Entry>(&up_spec())
            .unwrap()
            .dispatch_with_dims(
                &routed_up::Args {
                    normalized: &normalized,
                    routes: CertifiedTensor::host(&local),
                    sources: CertifiedTensor::host(&sources),
                    expert_up: &weights,
                    tier_up: None,
                    up_scale: Some(&up_scale),
                    product: &mut up,
                },
                &Default::default(),
                &[("TR", 0)],
            )
            .unwrap();

        assert_eq!(read_floats(BF16, &gated), [[0.; 64], [1024.; 64], [96.; 64]].concat());
        assert_eq!(read_floats(BF16, &up), [[0.; 64], [4096.; 64], [16.; 64]].concat());
    }
}

#[test]
fn vulkan_ownership_forms() {
    for rebase in [false, true] {
        formation::vulkan::<routed_own_routes::Entry>(&routed_own_routes::Spec {
            rebase,
            precision: Exact,
        });
    }
    formation::vulkan::<routed_own_sources::Entry>(&routed_own_sources::Spec { precision: Exact });
    formation::vulkan::<routed_group_sources::Entry>(&routed_group_sources::Spec { precision: Exact });
    formation::vulkan::<routed_group::Entry>(&routed_group::Spec { precision: Exact });
    formation::vulkan::<routed_scatter::Entry>(&scatter_spec());
    formation::vulkan::<routed_combine::Entry>(&combine_spec());
    formation::vulkan::<routed_gate_up::Entry>(&gate_up_spec());
    formation::vulkan::<routed_up::Entry>(&up_spec());
}
