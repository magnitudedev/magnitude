//! Expert ownership (E-split) kernel tests: `routed_own_routes`,
//! `routed_own_sources`, negative-route handling in `routed_group`,
//! negative-inverse handling in `routed_combine` and `routed_scatter`,
//! `record == -1` scale-read safety in `routed_gate_up` / `routed_up`,
//! and offline Vulkan SPIR-V formation + contract checks.

mod common;
mod declared;

use magnitude_kernels::{
    constants, routed_combine, routed_gate_up, routed_group, routed_own_routes, routed_own_sources,
    routed_scatter, routed_up,
};
use seismic::coverage::{InProcess, Progress, Toolchain, form_requests};
use seismic::{BackendName, Element, KernelRequest};

fn devices() -> Vec<seismic::Device> {
    use seismic::BackendName::{Cpu, Cuda, Metal, Vulkan};
    seismic_native_tests::first_and_cpu(&[Cuda, Metal], &[Cuda, Metal, Vulkan, Cpu])
}

fn spec_for(_device: &seismic::Device, statics: &[(&str, u64)]) -> seismic::NativeSpecialization {
    let mut spec = seismic::NativeSpecialization::new();
    for &(name, value) in statics {
        spec = spec.with_static(name, value);
    }
    spec
}

fn i32_tensor(device: &seismic::Device, shape: &[usize], values: &[i32]) -> seismic::Tensor {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let shape: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    seismic::Tensor::from_host(&seismic::Charges::tally(device), Element::i32(), &shape, &bytes)
        .unwrap()
}

fn f32_tensor(device: &seismic::Device, shape: &[usize], values: &[f32]) -> seismic::Tensor {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let shape: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    seismic::Tensor::from_host(&seismic::Charges::tally(device), Element::f32(), &shape, &bytes)
        .unwrap()
}

fn bf16_tensor(device: &seismic::Device, shape: &[usize], values: &[f32]) -> seismic::Tensor {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|&v| ((seismic_lang::registry::bf16_round(v).to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let shape: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    seismic::Tensor::from_host(&seismic::Charges::tally(device), Element::bf16(), &shape, &bytes)
        .unwrap()
}

fn read_i32(tensor: &seismic::Tensor) -> Vec<i32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_f32(tensor: &seismic::Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_bf16(tensor: &seismic::Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(2)
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(c.try_into().unwrap())) << 16))
        .collect()
}

#[test]
fn own_routes_and_sources() {
    let (m, k) = (3usize, 4usize);
    let routes = vec![0, 3, 5, 7, 2, 4, 6, 1, 4, 5, 7, 0];
    let (e_start, e_end) = (4i32, 8i32);
    let expected_routes: Vec<i32> = routes
        .iter()
        .map(|&e| if e >= e_start && e < e_end { e - e_start } else { -1 })
        .collect();
    let expected_global_routes: Vec<i32> = routes
        .iter()
        .map(|&e| if e >= e_start && e < e_end { e } else { -1 })
        .collect();
    let mut expected_sources = expected_routes.clone();
    expected_sources.extend(std::iter::repeat_n(-1i32, m * k));

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let routes_t = i32_tensor(&device, &[m, k], &routes);

        let own_routes_entry = declared::prepared(
            &device,
            &routed_own_routes::native_entry(),
            &seismic::NativeSpecialization::new(),
        )
        .unwrap();
        let own_routes = own_routes_entry
            .call(
                &charges,
                routed_own_routes::Args {
                    routes: &routes_t,
                    e_start,
                    e_end,
                    rebase: 1,
                },
            )
            .unwrap()
            .value;
        assert_eq!(
            read_i32(&own_routes),
            expected_routes,
            "{:?} routed_own_routes (rebase=1)",
            device.backend()
        );

        let own_routes_global = own_routes_entry
            .call(
                &charges,
                routed_own_routes::Args {
                    routes: &routes_t,
                    e_start,
                    e_end,
                    rebase: 0,
                },
            )
            .unwrap()
            .value;
        assert_eq!(
            read_i32(&own_routes_global),
            expected_global_routes,
            "{:?} routed_own_routes (rebase=0)",
            device.backend()
        );

        let own_sources = declared::prepared(
            &device,
            &routed_own_sources::native_entry(),
            &seismic::NativeSpecialization::new(),
        )
        .unwrap()
        .call(
            &charges,
            routed_own_sources::Args {
                routes: &routes_t,
                e_start,
                e_end,
            },
        )
        .unwrap()
        .value;
        assert_eq!(
            read_i32(&own_sources),
            expected_sources,
            "{:?} routed_own_sources",
            device.backend()
        );
    }
}

#[test]
fn group_negative_routes_and_empty_rank() {
    let (m, e, k, t) = (4usize, 8usize, 4usize, 32usize);
    let b = (m * k + e.min(m * k) * (t - 1)).div_ceil(t);

    let cases: [(&str, Vec<i32>); 2] = [
        (
            "mixed",
            vec![
                -1, 2, -1, 0,
                5, -1, 2, -1,
                -1, -1, -1, -1,
                0, 5, -1, 7,
            ],
        ),
        ("all_unowned", vec![-1; m * k]),
    ];

    for (label, routes) in cases {
        for device in devices() {
            let charges = seismic::Charges::tally(&device);
            let spec = spec_for(&device, &[("E", e as u64), ("K", k as u64)]);
            let native = declared::prepared(
                &device,
                &routed_group::native_entry(),
                &spec,
            )
            .unwrap();

            // Pre-fill mutable buffers with dirty sentinel values to verify overwrite.
            let mut counts = i32_tensor(&device, &[e], &vec![99; e]);
            let mut order = i32_tensor(&device, &[b, t], &vec![99; b * t]);
            let mut inverse = i32_tensor(&device, &[m, k], &vec![77; m * k]);
            let mut blocks = i32_tensor(&device, &[b], &vec![99; b]);
            let mut used = i32_tensor(&device, &[1], &[99]);

            native
                .call(
                    &charges,
                    routed_group::Args {
                        first: &i32_tensor(&device, &[1], &[0]),
                        rows: &i32_tensor(&device, &[1], &[m as i32]),
                        routes: &i32_tensor(&device, &[m, k], &routes),
                        counts: &mut counts,
                        order: &mut order,
                        inverse: &mut inverse,
                        blocks: &mut blocks,
                        used: &mut used,
                    },
                )
                .unwrap();

            let counts_v = read_i32(&counts);
            let order_v = read_i32(&order);
            let inverse_v = read_i32(&inverse);
            let blocks_v = read_i32(&blocks);
            let used_v = read_i32(&used);

            let mut expected_counts = vec![0i32; e];
            for &r in &routes {
                if r >= 0 {
                    expected_counts[r as usize] += 1;
                }
            }
            assert_eq!(counts_v, expected_counts, "{:?} {label} counts", device.backend());

            let expected_used: i32 = expected_counts
                .iter()
                .map(|&c| if c == 0 { 0 } else { (c as usize).div_ceil(t) as i32 })
                .sum();
            assert_eq!(used_v, vec![expected_used], "{:?} {label} used", device.backend());

            for row in 0..m {
                for choice in 0..k {
                    let r = routes[row * k + choice];
                    let inv = inverse_v[row * k + choice];
                    if r < 0 {
                        assert_eq!(inv, -1, "{:?} {label} inverse[{row},{choice}]", device.backend());
                    } else {
                        assert!(inv >= 0, "{:?} {label} owned inverse[{row},{choice}]", device.backend());
                        let blk = (inv as usize) / t;
                        let lane = (inv as usize) % t;
                        assert_eq!(blocks_v[blk], r, "{:?} {label} blocks[{blk}]", device.backend());
                        assert_eq!(order_v[blk * t + lane], row as i32, "{:?} {label} order", device.backend());
                    }
                }
            }
        }
    }
}

#[test]
fn scatter_and_combine_negative_inverse() {
    let (m, h, k, b, t, s) = (3usize, 64usize, 4usize, 2usize, 32usize, 64usize);
    let expert_output: Vec<f32> = (0..b * t * h)
        .map(|i| (((i % 17) as f32) - 8.0) * 0.125)
        .collect();
    let base: Vec<f32> = (0..m * h).map(|i| ((i % 11) as f32) * 0.25).collect();
    let weights: Vec<f32> = (0..m * k).map(|i| 0.1 + (i as f32) * 0.05).collect();
    // Row 0: mixed valid and -1; Row 1: all -1; Row 2: all valid.
    let inverse = vec![
        0, -1, 5, -1,
        -1, -1, -1, -1,
        1, 2, 3, 4,
    ];

    let mut expected_scatter = vec![0.0f32; m * h];
    for row in 0..m {
        for col in 0..h {
            let mut acc = 0.0f32;
            for choice in 0..k {
                let pos = inverse[row * k + choice];
                if pos >= 0 {
                    acc = weights[row * k + choice].mul_add(expert_output[pos as usize * h + col], acc);
                }
            }
            expected_scatter[row * h + col] = base[row * h + col] + acc;
        }
    }

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let out = declared::prepared(
            &device,
            &routed_scatter::native_entry_with(routed_scatter::Elements {
                A: Element::bf16(),
                R: Element::f32(),
            }),
            &seismic::NativeSpecialization::new(),
        )
        .unwrap()
        .call(
            &charges,
            routed_scatter::Args {
                base: &f32_tensor(&device, &[m, h], &base),
                expert_output: &bf16_tensor(&device, &[b, t, h], &expert_output),
                inverse: &i32_tensor(&device, &[m, k], &inverse),
                weights: &f32_tensor(&device, &[m, k], &weights),
            },
        )
        .unwrap()
        .value;
        let actual = read_f32(&out);
        for (i, (&a, &e)) in actual.iter().zip(expected_scatter.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1e-3,
                "{:?} scatter[{i}]: actual={a}, expected={e}",
                device.backend()
            );
        }

        // Also test routed_combine with zero shared weights so output == residual + selected.
        let zeros_sh = vec![0.0f32; s * h];
        let zeros_hs = vec![0.0f32; h * s];
        let norm = vec![0.0f32; m * h];
        let coeff = vec![1.0f32; m];
        let combine_spec = spec_for(
            &device,
            &[
                ("H", h as u64), ("SN", 1), ("IN", 0), ("K", k as u64), ("S", s as u64),
                ("SGS", 0), ("SUS", 0), ("SDS", 0), ("SRHT", 0), ("SRHTD", 0),
            ],
        );
        let combine_out = declared::prepared(
            &device,
            &routed_combine::native_entry_with(routed_combine::Elements {
                A: Element::bf16(),
                SGW: Element::bf16(),
                SUW: Element::bf16(),
                SDW: Element::bf16(),
            }),
            &combine_spec,
        )
        .unwrap()
        .call(
            &charges,
            routed_combine::Args {
                residual: &f32_tensor(&device, &[m, h], &base),
                inject: &f32_tensor(&device, &[m, 0], &[]),
                expert_output: &bf16_tensor(&device, &[b, t, h], &expert_output),
                inverse: &i32_tensor(&device, &[m, k], &inverse),
                scores: &f32_tensor(&device, &[m, k], &weights),
                normalized: &bf16_tensor(&device, &[m, h], &norm),
                coefficient: &f32_tensor(&device, &[m], &coeff),
                shared_gate: &bf16_tensor(&device, &[s, h], &zeros_sh),
                shared_up: &bf16_tensor(&device, &[s, h], &zeros_sh),
                shared_down: &bf16_tensor(&device, &[h, s], &zeros_hs),
                shared_gate_scale: &f32_tensor(&device, &[0], &[]),
                shared_up_scale: &f32_tensor(&device, &[0], &[]),
                shared_down_scale: &f32_tensor(&device, &[0], &[]),
                srht: &i32_tensor(&device, &[0, 0], &[]),
                srht_down: &i32_tensor(&device, &[0, 0], &[]),
            },
        )
        .unwrap()
        .value;
        let combine_actual = read_f32(&combine_out);
        for (i, (&a, &e)) in combine_actual.iter().zip(expected_scatter.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1e-3,
                "{:?} combine[{i}]: actual={a}, expected={e}",
                device.backend()
            );
        }
    }
}

/// Regression test for CUDA `CombineEpi::drain_coalesced` (used by
/// `routed_combine_down` whenever `gemm_publish_row_coalesced` is selected,
/// e.g. prefill `M = 64` under `ExpertOwned` where unowned choices carry
/// `inverse[m, k] == -1`). Exercises full and partial N-tiles (`H = 192`),
/// mixed valid/`-1` rows, all-`-1` rows, and all-valid rows.
#[test]
fn combine_negative_inverse_coalesced_drain() {
    let (m, h, k, b, t, s) = (64usize, 192usize, 8usize, 4usize, 32usize, 256usize);
    let expert_output: Vec<f32> = (0..b * t * h)
        .map(|i| (((i % 23) as f32) - 11.0) * 0.0625)
        .collect();
    let residual: Vec<f32> = (0..m * h).map(|i| ((i % 13) as f32) * 0.125).collect();
    let scores: Vec<f32> = (0..m * k).map(|i| 0.05 + ((i % 9) as f32) * 0.03).collect();
    let total_slots = (b * t) as i32;
    let mut inverse = vec![-1i32; m * k];
    for row in 0..m {
        match row % 4 {
            // All unowned (-1)
            0 => {}
            // Mixed valid and -1 (alternating + sparse)
            1 => {
                for choice in 0..k {
                    if (row + choice) % 2 == 0 {
                        inverse[row * k + choice] = ((row * k + choice) as i32) % total_slots;
                    }
                }
            }
            // Only last choice owned
            2 => {
                inverse[row * k + (k - 1)] = (row as i32 * 7) % total_slots;
            }
            // All valid
            _ => {
                for choice in 0..k {
                    inverse[row * k + choice] = ((row * 3 + choice * 5) as i32) % total_slots;
                }
            }
        }
    }

    let mut expected = vec![0.0f32; m * h];
    for row in 0..m {
        for col in 0..h {
            let mut acc = 0.0f32;
            for choice in 0..k {
                let pos = inverse[row * k + choice];
                if pos >= 0 {
                    acc = scores[row * k + choice]
                        .mul_add(expert_output[pos as usize * h + col], acc);
                }
            }
            expected[row * h + col] = residual[row * h + col] + acc;
        }
    }

    let zeros_sh = vec![0.0f32; s * h];
    let zeros_hs = vec![0.0f32; h * s];
    let norm = vec![0.0f32; m * h];
    let coeff = vec![1.0f32; m];

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let combine_spec = spec_for(
            &device,
            &[
                ("H", h as u64), ("SN", 1), ("IN", 0), ("K", k as u64), ("S", s as u64),
                ("SGS", 0), ("SUS", 0), ("SDS", 0), ("SRHT", 0), ("SRHTD", 0),
            ],
        );
        let combine_out = declared::prepared(
            &device,
            &routed_combine::native_entry_with(routed_combine::Elements {
                A: Element::bf16(),
                SGW: Element::bf16(),
                SUW: Element::bf16(),
                SDW: Element::bf16(),
            }),
            &combine_spec,
        )
        .unwrap()
        .call(
            &charges,
            routed_combine::Args {
                residual: &f32_tensor(&device, &[m, h], &residual),
                inject: &f32_tensor(&device, &[m, 0], &[]),
                expert_output: &bf16_tensor(&device, &[b, t, h], &expert_output),
                inverse: &i32_tensor(&device, &[m, k], &inverse),
                scores: &f32_tensor(&device, &[m, k], &scores),
                normalized: &bf16_tensor(&device, &[m, h], &norm),
                coefficient: &f32_tensor(&device, &[m], &coeff),
                shared_gate: &bf16_tensor(&device, &[s, h], &zeros_sh),
                shared_up: &bf16_tensor(&device, &[s, h], &zeros_sh),
                shared_down: &bf16_tensor(&device, &[h, s], &zeros_hs),
                shared_gate_scale: &f32_tensor(&device, &[0], &[]),
                shared_up_scale: &f32_tensor(&device, &[0], &[]),
                shared_down_scale: &f32_tensor(&device, &[0], &[]),
                srht: &i32_tensor(&device, &[0, 0], &[]),
                srht_down: &i32_tensor(&device, &[0, 0], &[]),
            },
        )
        .unwrap()
        .value;
        let actual = read_f32(&combine_out);
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1e-2,
                "{:?} coalesced combine[{i}]: actual={a}, expected={e}",
                device.backend()
            );
        }
    }
}

#[test]
fn gate_up_and_up_unowned_with_scales() {
    let (m, h, e, k, f) = (1usize, 64usize, 2usize, 2usize, 64usize);
    let x = vec![1.0f32; m * h];
    let w = vec![0.25f32; e * f * h];
    let scales = vec![1.5f32; e];
    // Choice 0 is unowned (-1), choice 1 is owned (0).
    let routes = vec![-1i32, 0i32];
    let sources = vec![-1i32, 0i32, -1i32, -1i32];

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let bf16 = Element::bf16();
        let x_t = bf16_tensor(&device, &[m, h], &x);
        let r_t = i32_tensor(&device, &[m, k], &routes);
        let w_t = bf16_tensor(&device, &[e, f, h], &w);
        let empty_tier = bf16_tensor(&device, &[0, f, h], &[]);
        let sc_t = f32_tensor(&device, &[e, 1], &scales);

        let gu_spec = spec_for(
            &device,
            &[
                ("H", h as u64),
                ("K", k as u64),
                ("F", f as u64),
                ("GS", e as u64),
                ("GR", 1),
                ("US", e as u64),
                ("UR", 1),
                ("LB", 0),
                ("RHT", 0),
            ],
        );
        let gu_kernel = declared::prepared(
            &device,
            &routed_gate_up::native_entry_with(routed_gate_up::Elements {
                A: bf16,
                EGW: bf16,
                EUW: bf16,
            }),
            &gu_spec,
        )
        .unwrap();
        let up_spec = spec_for(
            &device,
            &[("H", h as u64), ("K", k as u64), ("F", f as u64), ("US", e as u64), ("UR", 1)],
        );
        let up_kernel = declared::prepared(
            &device,
            &routed_up::native_entry_with(routed_up::Elements { A: bf16, EUW: bf16 }),
            &up_spec,
        )
        .unwrap();

        for (mode, xs, s_vals) in [
            ("sourced", constants::SOURCE_ROWS as usize, &sources[..]),
            ("resident_xs0", 0usize, &[][..]),
        ] {
            let s_t = i32_tensor(&device, &[xs, m, k], s_vals);
            let gu_out = gu_kernel
                .call(
                    &charges,
                    routed_gate_up::Args {
                        normalized: &x_t,
                        routes: &r_t,
                        sources: &s_t,
                        expert_gate: &w_t,
                        expert_up: &w_t,
                        tier_gate: &empty_tier,
                        tier_up: &empty_tier,
                        activation: 0,
                        gate_scale: &sc_t,
                        up_scale: &sc_t,
                        glu_limit: &i32_tensor(&device, &[0, 0], &[]),
                        rht: &i32_tensor(&device, &[0, 0], &[]),
                    },
                )
                .unwrap()
                .value;
            let gu_vals = read_bf16(&gu_out);
            assert!(
                gu_vals[..f].iter().all(|&v| v == 0.0),
                "{:?} {mode} routed_gate_up unowned choice must be zero",
                device.backend()
            );
            assert!(
                gu_vals[f..].iter().all(|&v| v > 0.0),
                "{:?} {mode} routed_gate_up owned choice must be non-zero",
                device.backend()
            );

            let up_out = up_kernel
                .call(
                    &charges,
                    routed_up::Args {
                        normalized: &x_t,
                        routes: &r_t,
                        sources: &s_t,
                        expert_up: &w_t,
                        tier_up: &empty_tier,
                        up_scale: &sc_t,
                        activation: 2,
                    },
                )
                .unwrap()
                .value;
            let up_vals = read_bf16(&up_out);
            assert!(
                up_vals[..f].iter().all(|&v| v == 0.0),
                "{:?} {mode} routed_up unowned choice must be zero",
                device.backend()
            );
            assert!(
                up_vals[f..].iter().all(|&v| v > 0.0),
                "{:?} {mode} routed_up owned choice must be non-zero",
                device.backend()
            );
        }
    }
}

#[test]
fn vulkan_ownership_forms() {
    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let req = |entry: &'static str, elements: &[(&str, Element)], statics: &[(&str, u64)]| KernelRequest {
        backend: BackendName::Vulkan,
        entry,
        elements: elements.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        statics: statics.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
    };
    let requests = vec![
        req("routed_own_routes", &[], &[]),
        req("routed_own_sources", &[], &[]),
        req("routed_group", &[], &[("E", 32), ("K", 4)]),
        req("routed_scatter", &[("A", bf16), ("R", f32_el)], &[]),
        req(
            "routed_combine",
            &[("A", bf16), ("SGW", bf16), ("SUW", bf16), ("SDW", bf16)],
            &[
                ("H", 256), ("SN", 1), ("IN", 0), ("K", 4), ("S", 128),
                ("SGS", 0), ("SUS", 0), ("SDS", 0), ("SRHT", 0), ("SRHTD", 0),
            ],
        ),
        req(
            "routed_gate_up",
            &[("A", bf16), ("EGW", bf16), ("EUW", bf16)],
            &[
                ("H", 256), ("K", 4), ("F", 128),
                ("GS", 32), ("GR", 1), ("US", 32), ("UR", 1), ("LB", 0), ("RHT", 0),
            ],
        ),
        req(
            "routed_up",
            &[("A", bf16), ("EUW", bf16)],
            &[("H", 256), ("K", 4), ("F", 128), ("US", 32), ("UR", 1)],
        ),
    ];
    let results = form_requests(&module, &toolchain, &InProcess, &requests, &Progress::default());
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(request, result)| result.err().map(|error| format!("{request}: {error:?}")))
        .collect();
    assert!(failed.is_empty(), "Vulkan formation failures: {failed:#?}");
}
