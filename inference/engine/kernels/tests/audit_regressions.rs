//! Regression checks for the 4 cross-backend kernel/shader fixes from the
//! 85128d67c8 audit:
//! 1. Vulkan `project_segments` NVFP4 operand recipe 1 (`PROJECTION_STAGED` order + `Out` parameter).
//! 2. Metal `projection.h` 16-byte pointer alignment before `uint4` stores on 4-byte views.
//! 3. CUDA `routed_experts` / `routed_experts_up` single descriptor list when `BM == DOWN_BM`.
//! 4. `attention_rel_bias` partition doubling scoped to CUDA verify (`M > 1`).

mod common;

use magnitude_kernels::{
    attention_output, attention_prefill, attention_project, attention_rel_bias, constants,
    dense_expand, dense_output, dense_up, per_layer_gate, project_rows, project_segments,
    readout_head_rows, routed_down, routed_expand, routed_experts, routed_experts_up,
    routed_gate_up, routed_output,
};
use seismic::coverage::{form_requests, form_requests_on_bases, InProcess, Progress, Toolchain};
use seismic::{BackendName, Charges, Element, Entry as _, EntryContract, KernelRequest, NativeSpecialization};
use seismic_lang::registry::{self, Layout};

struct OverrideDevice {
    backend: BackendName,
    overrides: &'static [(&'static str, u64)],
}

impl seismic::device::DeviceValues for OverrideDevice {
    fn value(&self, name: &str) -> u64 {
        self.overrides
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| *v)
            .unwrap_or_else(|| seismic::device::BackendFloor(self.backend).value(name))
    }

    fn measured(&self, name: &str) -> Option<u64> {
        seismic::device::BackendFloor(self.backend).measured(name)
    }
}

#[test]
fn vulkan_project_segments_nvfp4_recipe1_compiles() {
    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let nvfp4 = Element::stored("nvfp4g16", Layout::Rows16).unwrap();
    let q8 = Element::stored("q8g32s", Layout::Rows16).unwrap();
    let bf16 = Element::bf16();
    let implementation =
        seismic::generated::native_implementation_for_backend::<project_segments::Entry>(
            BackendName::Vulkan,
        )
        .unwrap()
        .expect("project_segments has a Vulkan implementation");
    let mut requests = Vec::new();
    for (weight, ws) in [(nvfp4, 0u64), (q8, 0u64), (nvfp4, 1u64)] {
        let values = [
            ("K", 64u64),
            ("N0", 32),
            ("N1", 32),
            ("N2", 32),
            ("N3", 32),
            ("WS0", ws),
            ("WS1", ws),
            ("WS2", ws),
            ("WS3", ws),
        ];
        let statics = implementation
            .statics
            .iter()
            .map(|name| {
                let (_, v) = values
                    .iter()
                    .find(|(k, _)| k == name)
                    .unwrap_or_else(|| panic!("missing static `{name}`"));
                (name.clone(), *v)
            })
            .collect();
        requests.push(KernelRequest {
            backend: BackendName::Vulkan,
            entry: project_segments::Entry::NAME,
            elements: [
                ("A".to_owned(), bf16),
                ("Y".to_owned(), bf16),
                ("W0".to_owned(), weight),
                ("W1".to_owned(), weight),
                ("W2".to_owned(), weight),
                ("W3".to_owned(), weight),
            ]
            .into_iter()
            .collect(),
            statics,
        });
    }
    let results = form_requests(&module, &toolchain, &InProcess, &requests, &Progress::default());
    assert_eq!(results.len(), requests.len());
    for (req, res) in requests.iter().zip(results) {
        if let Err(err) = res {
            panic!("Vulkan project_segments failed to form ({req}): {err}");
        }
    }
}

fn encode_16bit(element: Element, values: &[f32]) -> Vec<u8> {
    if element == Element::bf16() {
        values
            .iter()
            .flat_map(|v| ((registry::bf16_round(*v).to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    } else if element == Element::f16() {
        values
            .iter()
            .flat_map(|v| registry::f16_bits(*v).to_le_bytes())
            .collect()
    } else {
        panic!("expected bf16 or f16, got {element:?}");
    }
}

fn decode_16bit(element: Element, bytes: &[u8]) -> Vec<f32> {
    if element == Element::bf16() {
        bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect()
    } else if element == Element::f16() {
        bytes
            .chunks_exact(2)
            .map(|b| registry::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    } else {
        panic!("expected bf16 or f16, got {element:?}");
    }
}

fn round_16bit(element: Element, value: f32) -> f32 {
    if element == Element::bf16() {
        registry::bf16_round(value)
    } else if element == Element::f16() {
        registry::f16_round(value)
    } else {
        panic!("expected bf16 or f16, got {element:?}");
    }
}

#[test]
fn metal_gemm_4byte_offset_subviews_match_scalar_reference() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Metal) else {
        return;
    };
    let charges = Charges::tally(&device);
    let m = 65usize;
    let k = 64usize;
    let n = 16usize;

    let src_vals: Vec<f32> = (0..m * k)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
        .collect();
    let w_vals: Vec<f32> = (0..n * k)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.0625)
        .collect();
    let u_vals: Vec<f32> = (0..n * k)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.0625)
        .collect();
    let empty_f32 = seismic::Tensor::from_host(&charges, Element::f32(), &[0], &[]).unwrap();
    let empty_glu = seismic::Tensor::from_host(&charges, Element::i32(), &[0, 0], &[]).unwrap();
    let out_rows_bytes: Vec<u8> = (0..m as i32).flat_map(|r| r.to_le_bytes()).collect();
    let out_rows =
        seismic::Tensor::from_host(&charges, Element::i32(), &[m as u64], &out_rows_bytes).unwrap();
    let ones_f32 = vec![1.0f32; k];
    let norm_f32 = seismic::Tensor::from_host(
        &charges,
        Element::f32(),
        &[k as u64],
        &ones_f32
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();

    for elem in [Element::bf16(), Element::f16()] {
        let src_host: Vec<f32> = src_vals.iter().map(|&v| round_16bit(elem, v)).collect();
        let w_host: Vec<f32> = w_vals.iter().map(|&v| round_16bit(elem, v)).collect();
        let u_host: Vec<f32> = u_vals.iter().map(|&v| round_16bit(elem, v)).collect();

        let src_tensor = seismic::Tensor::from_host(
            &charges,
            elem,
            &[m as u64, k as u64],
            &encode_16bit(elem, &src_host),
        )
        .unwrap();
        let residual_tensor = seismic::Tensor::from_host(
            &charges,
            Element::f32(),
            &[m as u64, k as u64],
            &src_host
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let w_tensor = seismic::Tensor::from_host(
            &charges,
            elem,
            &[n as u64, k as u64],
            &encode_16bit(elem, &w_host),
        )
        .unwrap();
        let u_tensor = seismic::Tensor::from_host(
            &charges,
            elem,
            &[n as u64, k as u64],
            &encode_16bit(elem, &u_host),
        )
        .unwrap();

        let mut expected_store = vec![0.0f32; m * n];
        let mut expected_silu = vec![0.0f32; m * n];
        let mut expected_glu = vec![0.0f32; m * n];
        for r in 0..m {
            let sq_sum: f32 = src_host[r * k..(r + 1) * k].iter().map(|v| v * v).sum();
            let inv = 1.0f32 / (sq_sum / k as f32 + 1e-5f32).sqrt();
            for c in 0..n {
                let mut acc_plain = 0.0f32;
                let mut acc_w = 0.0f32;
                let mut acc_u = 0.0f32;
                for j in 0..k {
                    acc_plain += src_host[r * k + j] * w_host[c * k + j];
                    let x = round_16bit(elem, src_host[r * k + j] * inv);
                    acc_w += x * w_host[c * k + j];
                    acc_u += x * u_host[c * k + j];
                }
                expected_store[r * n + c] = round_16bit(elem, acc_plain);
                let rw = round_16bit(elem, acc_w);
                let ru = round_16bit(elem, acc_u);
                let silu_w = rw / (1.0f32 + (-rw).exp());
                expected_silu[r * n + c] = round_16bit(elem, silu_w);
                expected_glu[r * n + c] = round_16bit(elem, round_16bit(elem, silu_w) * ru);
            }
        }

        // Test Store<A> (`project_rows`), Activated<A> (`dense_up`), Glu<A> (`dense_expand`)
        // across both TALL=0 (gemm_tensor/gemm_coalesce path on Metal 4) and TALL=1.
        for tall in [0u64, 1u64] {
            let proj_entry = project_rows::native_entry_with(project_rows::Elements {
                A: elem,
                W: elem,
                Y: elem,
            });
            let proj_on = proj_entry.offered(&device).unwrap().unwrap();
            let proj_statics = NativeSpecialization::new()
                .with_static("G", 1)
                .with_static("K", k as u64)
                .with_static("N", n as u64)
                .with_static("WS", 0)
                .with_static("WB", 0)
                .with_static("RHT", 0);
            let mut proj_spec = proj_on.default_specialization(&proj_statics).unwrap();
            proj_spec = proj_spec.with_param("TALL", tall).with_param("PACK", 0);
            if proj_on.validate(&proj_spec).is_ok() {
                let kernel = proj_entry.prepare(&device, &proj_spec).unwrap();
                let mut results = Vec::new();
                for offset in [0u64, 4u64] {
                    let backing =
                        seismic::Tensor::zeros(&charges, elem, &[m as u64 * n as u64 + 4]).unwrap();
                    let mut out_view = backing.region(elem, &[m as u64, n as u64], offset).unwrap();
                    kernel
                        .call_into(
                            &charges,
                            project_rows::Args {
                                source: &src_tensor,
                                weight: &w_tensor,
                                weight_scale: &empty_f32,
                                weight_bound: &empty_f32,
                                rht: &empty_glu,
                            },
                            project_rows::OutputArgs {
                                value: &mut out_view,
                            },
                        )
                        .unwrap();
                    let got = decode_16bit(elem, &out_view.read_to_host().unwrap());
                    for (idx, (&actual, &exp)) in got.iter().zip(&expected_store).enumerate() {
                        let tol = 0.05 + 0.02 * exp.abs();
                        assert!(
                            (actual - exp).abs() <= tol,
                            "project_rows {elem:?} tall={tall} offset={offset} idx={idx}: got {actual}, expected {exp}"
                        );
                    }
                    results.push(got);
                }
                assert_eq!(
                    results[0], results[1],
                    "project_rows {elem:?} tall={tall} offset 0 vs 4"
                );
            }

            let up_entry = dense_up::native_entry_with(dense_up::Elements {
                A: elem,
                NW: Element::f32(),
                UW: elem,
            });
            let up_on = up_entry.offered(&device).unwrap().unwrap();
            let up_statics = NativeSpecialization::new()
                .with_static("H", k as u64)
                .with_static("F", n as u64)
                .with_static("US", 0);
            let mut up_spec = up_on.default_specialization(&up_statics).unwrap();
            up_spec = up_spec.with_param("TALL", tall).with_param("PACK", 0);
            if up_on.validate(&up_spec).is_ok() {
                let kernel = up_entry.prepare(&device, &up_spec).unwrap();
                let mut results = Vec::new();
                for offset in [0u64, 4u64] {
                    let backing =
                        seismic::Tensor::zeros(&charges, elem, &[m as u64 * n as u64 + 4]).unwrap();
                    let mut out_view = backing.region(elem, &[m as u64, n as u64], offset).unwrap();
                    kernel
                        .call_into(
                            &charges,
                            dense_up::Args {
                                residual: &residual_tensor,
                                norm: &norm_f32,
                                up_weight: &w_tensor,
                                out_rows: &out_rows,
                                eps: 1e-5,
                                activation: 0,
                                up_scale: &empty_f32,
                            },
                            dense_up::OutputArgs {
                                value: &mut out_view,
                            },
                        )
                        .unwrap();
                    let got = decode_16bit(elem, &out_view.read_to_host().unwrap());
                    for (idx, (&actual, &exp)) in got.iter().zip(&expected_silu).enumerate() {
                        let tol = 0.05 + 0.02 * exp.abs();
                        assert!(
                            (actual - exp).abs() <= tol,
                            "dense_up {elem:?} tall={tall} offset={offset} idx={idx}: got {actual}, expected {exp}"
                        );
                    }
                    results.push(got);
                }
                assert_eq!(
                    results[0], results[1],
                    "dense_up {elem:?} tall={tall} offset 0 vs 4"
                );
            }

            let exp_entry = dense_expand::native_entry_with(dense_expand::Elements {
                A: elem,
                NW: Element::f32(),
                GW: elem,
                UW: elem,
            });
            let exp_on = exp_entry.offered(&device).unwrap().unwrap();
            let exp_statics = NativeSpecialization::new()
                .with_static("H", k as u64)
                .with_static("F", n as u64)
                .with_static("GS", 0)
                .with_static("US", 0)
                .with_static("GB", 0)
                .with_static("UB", 0)
                .with_static("LB", 0)
                .with_static("RHT", 0);
            let mut exp_spec = exp_on.default_specialization(&exp_statics).unwrap();
            exp_spec = exp_spec.with_param("TALL", tall).with_param("PACK", 0);
            if exp_on.validate(&exp_spec).is_ok() {
                let kernel = exp_entry.prepare(&device, &exp_spec).unwrap();
                let mut results = Vec::new();
                for offset in [0u64, 4u64] {
                    let backing =
                        seismic::Tensor::zeros(&charges, elem, &[m as u64 * n as u64 + 4]).unwrap();
                    let mut out_view = backing.region(elem, &[m as u64, n as u64], offset).unwrap();
                    kernel
                        .call_into(
                            &charges,
                            dense_expand::Args {
                                residual: &residual_tensor,
                                norm: &norm_f32,
                                gate_weight: &w_tensor,
                                up_weight: &u_tensor,
                                out_rows: &out_rows,
                                eps: 1e-5,
                                activation: 0,
                                gate_scale: &empty_f32,
                                up_scale: &empty_f32,
                                gate_bound: &empty_f32,
                                up_bound: &empty_f32,
                                glu_limit: &empty_glu,
                                rht: &empty_glu,
                            },
                            dense_expand::OutputArgs {
                                value: &mut out_view,
                            },
                        )
                        .unwrap();
                    let got = decode_16bit(elem, &out_view.read_to_host().unwrap());
                    for (idx, (&actual, &exp)) in got.iter().zip(&expected_glu).enumerate() {
                        let tol = 0.05 + 0.02 * exp.abs();
                        assert!(
                            (actual - exp).abs() <= tol,
                            "dense_expand {elem:?} tall={tall} offset={offset} idx={idx}: got {actual}, expected {exp}"
                        );
                    }
                    results.push(got);
                }
                assert_eq!(
                    results[0], results[1],
                    "dense_expand {elem:?} tall={tall} offset 0 vs 4"
                );
            }
        }
    }
}

#[test]
fn cuda_routed_experts_equal_tile_uses_single_descriptor_list() {
    let bf16 = Element::bf16();
    let nvfp4 = Element::stored("nvfp4g16", Layout::Rows16).unwrap();
    let cuda_dev = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[
            ("units", 128),
            ("shared_bytes_per_group", 101376),
            ("shared_bytes_per_unit", 101376),
            ("fp4_mma", 1),
        ],
    };
    let b = 1024u64;
    let dims = [
        ("H", 2304u64),
        ("F", 1152),
        ("E", 128),
        ("GS", 0),
        ("GR", 0),
        ("US", 0),
        ("UR", 0),
        ("DS", 0),
        ("DR", 0),
        ("RHT", 0),
        ("X", 0),
        ("QS", 0),
        ("R", 1),
        ("LB", 0),
        ("M", 512),
        ("B", b),
        ("T", 64),
        ("CD", 1),
    ];
    let elements = [
        ("A", bf16),
        ("EGW", nvfp4),
        ("EUW", nvfp4),
        ("EDW", nvfp4),
    ];
    let tiles_bytes = |elems: &[(&str, Element)], bm: u64, down_bm: u64| -> u64 {
        let sizing = routed_experts::Entry::contract_sizing(
            BackendName::Cuda,
            Some(&cuda_dev),
            elems,
            &dims,
            &[("INT8", 0), ("K64", 0), ("OPERAND", 0), ("BM", bm), ("DOWN_BM", down_bm)],
        )
        .unwrap();
        // `tiles` is the B * 8 or B * 16 scratch buffer.
        sizing
            .scratch
            .iter()
            .find(|s| s.bytes == b * 8 || s.bytes == b * 16)
            .expect("tiles scratch present")
            .bytes
    };
    assert_eq!(tiles_bytes(&elements, 64, 64), b * 8);
    assert_eq!(tiles_bytes(&elements, 32, 32), b * 8);
    assert_eq!(tiles_bytes(&elements, 64, 128), b * 16);
    let bf16_elements = [("A", bf16), ("EGW", bf16), ("EUW", bf16), ("EDW", bf16)];
    assert_eq!(tiles_bytes(&bf16_elements, 128, 128), b * 8);

    let up_dims = [
        ("H", 2304u64),
        ("F", 1152),
        ("E", 128),
        ("US", 0),
        ("UR", 0),
        ("DS", 0),
        ("DR", 0),
        ("X", 0),
        ("QS", 0),
        ("R", 1),
        ("M", 512),
        ("B", b),
        ("T", 64),
        ("CD", 1),
        ("RHT", 0),
    ];
    let up_elements = [("A", bf16), ("EUW", nvfp4), ("EDW", nvfp4)];
    let up_equal = routed_experts_up::Entry::contract_sizing(
        BackendName::Cuda,
        Some(&cuda_dev),
        &up_elements,
        &up_dims,
        &[("INT8", 0), ("K64", 0), ("OPERAND", 0), ("BM", 64), ("DOWN_BM", 64)],
    )
    .unwrap();
    assert!(up_equal.scratch.iter().any(|s| s.bytes == b * 8));
    assert!(!up_equal.scratch.iter().any(|s| s.bytes == b * 16));

    // Both CUDA down launches must read BM and DOWN_BM so equal-tile indexing uses list [0..B).
    for cuda_impl in [
        seismic::generated::native_implementation_for_backend::<routed_experts::Entry>(
            BackendName::Cuda,
        )
        .unwrap()
        .unwrap(),
        seismic::generated::native_implementation_for_backend::<routed_experts_up::Entry>(
            BackendName::Cuda,
        )
        .unwrap()
        .unwrap(),
    ] {
        let down = cuda_impl
            .launches
            .iter()
            .find(|l| l.kernel.ends_with("_down"))
            .unwrap();
        assert!(down.reads.iter().any(|r| r == "BM"));
        assert!(down.reads.iter().any(|r| r == "DOWN_BM"));
    }
}

#[test]
fn attention_rel_bias_partition_doubling_scoped_to_cuda_verify() {
    let bf16 = Element::bf16();
    let elements = [("A", bf16)];
    let m1_dims = [
        ("M", 1u64),
        ("T", 1024),
        ("KV", 8),
        ("G", 3),
        ("W", 128),
        ("EXT", 0),
        ("DR", 0),
        ("RE", 0),
        ("U", 0),
        ("SK", 0),
        ("R", 1),
    ];
    for backend in [BackendName::Vulkan, BackendName::Metal, BackendName::Cuda] {
        let params: &[(&str, u64)] = if backend == BackendName::Cuda {
            &[("ACC_F16", 0)]
        } else {
            &[]
        };
        let sizing = attention_rel_bias::Entry::contract_sizing(
            backend,
            None,
            &elements,
            &m1_dims,
            params,
        )
        .unwrap();
        let total: u64 = sizing.scratch.iter().map(|s| s.bytes).sum();
        assert_eq!(
            total, 199_680,
            "{backend:?} M=1 small decode must reserve 199,680 B, got {total}"
        );
    }

    // Verify Vulkan launch grid at M=1 uses 16 partitions (8 * 3 * 16 * 1 = 384 workgroups)
    // and at M=4 still uses 16 partitions; CUDA verify (M=4) doubles to 32 partitions.
    let m4_dims = [
        ("M", 4u64),
        ("T", 1024),
        ("KV", 8),
        ("G", 3),
        ("W", 128),
        ("EXT", 0),
        ("DR", 0),
        ("RE", 0),
        ("U", 0),
        ("SK", 0),
        ("R", 1),
    ];
    let vk_m4 = attention_rel_bias::Entry::contract_sizing(
        BackendName::Vulkan,
        None,
        &elements,
        &m4_dims,
        &[],
    )
    .unwrap();
    let vk_m4_total: u64 = vk_m4.scratch.iter().map(|s| s.bytes).sum();
    assert_eq!(vk_m4_total, 4 * 199_680);

    let cuda_m4 = attention_rel_bias::Entry::contract_sizing(
        BackendName::Cuda,
        None,
        &elements,
        &m4_dims,
        &[("ACC_F16", 0)],
    )
    .unwrap();
    let cuda_m4_total: u64 = cuda_m4.scratch.iter().map(|s| s.bytes).sum();
    assert_eq!(cuda_m4_total, 4 * 199_680 * 2);

    // Check Vulkan partial launch threadgroups at M=1, KV=8, G=3: 8 * 16 * 1 = 128 workgroups (KV-shared across G).
    let vk_impl = seismic::generated::native_implementation_for_backend::<attention_rel_bias::Entry>(
        BackendName::Vulkan,
    )
    .unwrap()
    .unwrap();
    let vk_partial = vk_impl
        .launches
        .iter()
        .find(|l| l.kernel == "attention_rel_bias_partial")
        .unwrap();
    fn dim_lookup<'a>(dims: &'a [(&str, u64)]) -> impl Fn(&str) -> Option<u64> + 'a {
        move |name: &str| dims.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
    }
    let no_params = |_: &str| None;
    let wg_m1: u64 = vk_partial
        .groups
        .iter()
        .map(|e| e.evaluate(&dim_lookup(&m1_dims), &no_params).unwrap())
        .product();
    assert_eq!(wg_m1, 128, "Vulkan M=1 KV-shared partial workgroups must be 128");

    // Check CUDA partial_verify launch y-extent at M=4 is 32, and M=1 partial launch y-extent is 16.
    let cuda_impl =
        seismic::generated::native_implementation_for_backend::<attention_rel_bias::Entry>(
            BackendName::Cuda,
        )
        .unwrap()
        .unwrap();
    let cuda_partial = cuda_impl
        .launches
        .iter()
        .find(|l| l.kernel == "attention_rel_bias_partial")
        .unwrap();
    let cuda_m1_y = cuda_partial.groups[1]
        .evaluate(&dim_lookup(&m1_dims), &no_params)
        .unwrap();
    assert_eq!(cuda_m1_y, 16, "CUDA M=1 partial partitions must be 16");
    let cuda_verify = cuda_impl
        .launches
        .iter()
        .find(|l| l.kernel == "attention_rel_bias_partial_verify")
        .unwrap();
    let cuda_m4_y = cuda_verify.groups[1]
        .evaluate(&dim_lookup(&m4_dims), &no_params)
        .unwrap();
    assert_eq!(cuda_m4_y, 32, "CUDA M=4 verify partitions must be 32");
}

#[test]
fn vulkan_attention_output_unrounded_forms() {
    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let implementation =
        seismic::generated::native_implementation_for_backend::<attention_output::Entry>(
            BackendName::Vulkan,
        )
        .unwrap()
        .expect("attention_output has a Vulkan implementation");
    let bf16 = Element::bf16();
    let f16 = Element::f16();
    let q8 = Element::stored("q8g32s", Layout::Rows16).unwrap();
    let nvfp4 = Element::stored("nvfp4g16", Layout::Rows16).unwrap();
    let requests: Vec<KernelRequest> = [
        (bf16, bf16, 0u64, 1u64, 0u64),
        (f16, q8, 0u64, 4u64, 4u64),
        (bf16, nvfp4, 1u64, 4u64, 20u64),
    ]
    .into_iter()
    .map(|(act, weight, os, sn, in_dim)| {
        let values = [
            ("D", 256u64),
            ("SN", sn),
            ("IN", in_dim),
            ("Q", 4u64),
            ("W", 64u64),
            ("OS", os),
            ("RHT", 0u64),
        ];
        let statics = implementation
            .statics
            .iter()
            .map(|name| {
                let (_, v) = values
                    .iter()
                    .find(|(k, _)| k == name)
                    .unwrap_or_else(|| panic!("missing static `{name}`"));
                (name.clone(), *v)
            })
            .collect();
        KernelRequest {
            backend: BackendName::Vulkan,
            entry: attention_output::Entry::NAME,
            elements: [("A".to_owned(), act), ("OW".to_owned(), weight)]
                .into_iter()
                .collect(),
            statics,
        }
    })
    .collect();
    let results = form_requests(&module, &toolchain, &InProcess, &requests, &Progress::default());
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(req, res)| res.err().map(|err| format!("{req}: {err}")))
        .collect();
    assert!(
        failed.is_empty(),
        "Vulkan attention_output formation failures: {failed:#?}"
    );
}

#[test]
fn metal_attention_output_conditional_round_forms_and_parity() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Metal) else {
        return;
    };
    let charges = Charges::tally(&device);
    let implementation =
        seismic::generated::native_implementation::<attention_output::Entry>(&device)
            .unwrap()
            .expect("attention_output has a Metal implementation");
    let bf16 = Element::bf16();
    let f16 = Element::f16();
    let q8 = Element::stored("q8g32s", Layout::Rows32).unwrap();
    let nvfp4 = Element::stored("nvfp4g16", Layout::Rows32).unwrap();

    // 1. Compile all Metal launch forms for Residual, Scatter, and Scaled+Scatter
    //    with ConditionalRound (including the q8g32s@rows32 and nvfp4g16@rows32
    //    forms that exercise EpilogueRound<gemm_store<...>> and EpilogueRound<Scaled<...>>).
    for (act, weight, os, sn, in_dim, ob) in [
        (bf16, q8, 0u64, 1u64, 0u64, 0u64),
        (f16, q8, 0u64, 4u64, 4u64, 0u64),
        (bf16, nvfp4, 1u64, 4u64, 20u64, 0u64),
    ] {
        let values = [
            ("D", 256u64),
            ("SN", sn),
            ("IN", in_dim),
            ("Q", 4u64),
            ("W", 64u64),
            ("OS", os),
            ("OB", ob),
        ];
        let statics = implementation
            .statics
            .iter()
            .fold(NativeSpecialization::new(), |spec, name| {
                let (_, v) = values
                    .iter()
                    .find(|(k, _)| k == name)
                    .unwrap_or_else(|| panic!("missing static `{name}`"));
                spec.with_static(name, *v)
            });
        let spec = seismic::generated::native_default_specialization::<attention_output::Entry>(
            &device,
            &statics,
            &[("OW", weight), ("A", act)],
        )
        .unwrap()
        .unwrap_or_else(|| {
            panic!("Metal attention_output default specialization failed for A={act:?} OW={weight:?} OS={os} SN={sn} IN={in_dim}")
        });
        let entry = attention_output::native_entry_with(attention_output::Elements {
            OW: weight,
            A: act,
        });
        entry.prepare(&device, &spec).unwrap_or_else(|err| {
            panic!("Metal attention_output prepare failed for A={act:?} OW={weight:?} OS={os} SN={sn} IN={in_dim}: {err}")
        });
    }

    // 2. Live parity for Scaled + combed Scatter + ConditionalRound across both
    //    GEMV (M=1) and GEMM (M=32) paths and both unrounded=0 and unrounded=1.
    let d = 64usize;
    let q = 2usize;
    let w = 32usize;
    let k = q * w;
    let sn = 2usize;
    let in_dim = sn + sn * sn;
    let scale = 1.003_906_25f32; // non-trivial scale to exercise Scaled + BF16 rounding delta

    let static_values = [
        ("D", d as u64),
        ("SN", sn as u64),
        ("IN", in_dim as u64),
        ("Q", q as u64),
        ("W", w as u64),
        ("OS", 1u64),
        ("OB", 0u64),
        ("RHT", 0u64),
    ];
    let statics = implementation.statics.iter().fold(
        NativeSpecialization::new(),
        |spec, name| {
            let (_, v) = static_values
                .iter()
                .find(|(k, _)| k == name)
                .unwrap_or_else(|| panic!("missing static `{name}`"));
            spec.with_static(name, *v)
        },
    );
    let specialization =
        seismic::generated::native_default_specialization::<attention_output::Entry>(
            &device,
            &statics,
            &[("OW", bf16), ("A", bf16)],
        )
        .unwrap()
        .expect("attention_output specialization resolves on Metal");
    let entry = attention_output::native_entry_with(attention_output::Elements { OW: bf16, A: bf16 });
    let prepared = entry.prepare(&device, &specialization).unwrap();

    let weight_host: Vec<f32> = (0..d * k)
        .map(|i| round_16bit(bf16, (((i * 7 + 3) % 19) as f32 - 9.0) * 0.03125))
        .collect();
    let weight_tensor = seismic::Tensor::from_host(
        &charges,
        bf16,
        &[d as u64, k as u64],
        &encode_16bit(bf16, &weight_host),
    )
    .unwrap();
    let scale_tensor =
        seismic::Tensor::from_host(&charges, Element::f32(), &[1], &scale.to_le_bytes()).unwrap();
    let empty_f32 = seismic::Tensor::from_host(&charges, Element::f32(), &[0], &[]).unwrap();

    for m in [1usize, 32usize] {
        let gated_host: Vec<f32> = (0..m * k)
            .map(|i| round_16bit(bf16, (((i * 11 + 5) % 17) as f32 - 8.0) * 0.0625))
            .collect();
        let hidden_host: Vec<f32> = (0..m * sn * d)
            .map(|i| (((i * 5 + 1) % 23) as f32 - 11.0) * 0.1)
            .collect();
        let inject_host: Vec<f32> = (0..m * in_dim)
            .map(|i| 0.25 + ((i % 7) as f32) * 0.125)
            .collect();

        let gated_tensor = seismic::Tensor::from_host(
            &charges,
            bf16,
            &[m as u64, q as u64, w as u64],
            &encode_16bit(bf16, &gated_host),
        )
        .unwrap();
        let hidden_tensor = seismic::Tensor::from_host(
            &charges,
            Element::f32(),
            &[m as u64, (sn * d) as u64],
            &hidden_host
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let inject_tensor = seismic::Tensor::from_host(
            &charges,
            Element::f32(),
            &[m as u64, in_dim as u64],
            &inject_host
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let no_rht = seismic::Tensor::from_host(&charges, Element::i32(), &[0, 0], &[]).unwrap();
        for unrounded in [0i32, 1i32] {
            let out = prepared
                .call(
                    &charges,
                    attention_output::Args {
                        hidden: &hidden_tensor,
                        inject: &inject_tensor,
                        gated: &gated_tensor,
                        output_weight: &weight_tensor,
                        unrounded,
                        output_scale: &scale_tensor,
                        output_bound: &empty_f32,
                        rht: &no_rht,
                    },
                )
                .unwrap();
            let got_bytes = out.value.read_to_host().unwrap();
            let got: Vec<f32> = got_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            for row in 0..m {
                let inj = &inject_host[row * in_dim..(row + 1) * in_dim];
                let comb = &inj[sn..];
                for col in 0..d {
                    let mut dot = 0.0f32;
                    for j in 0..k {
                        dot += gated_host[row * k + j] * weight_host[col * k + j];
                    }
                    let scaled = dot * scale;
                    let value = if unrounded != 0 {
                        scaled
                    } else {
                        round_16bit(bf16, scaled)
                    };
                    for dst in 0..sn {
                        let mut acc = 0.0f32;
                        for src in 0..sn {
                            acc += comb[src * sn + dst]
                                * hidden_host[row * sn * d + src * d + col];
                        }
                        let expected = acc + value * inj[dst];
                        let actual = got[row * sn * d + dst * d + col];
                        let diff = (actual - expected).abs();
                        assert!(
                            diff <= 1e-4,
                            "M={m} unrounded={unrounded} row={row} dst={dst} col={col}: got {actual}, expected {expected} (diff={diff})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn routed_gate_up_part_late_4_matches_sourced_non_hits() {
    use seismic_lang::{
        entry::ElementBindings,
        failure::SourceTermination,
        interp::{Arg, Interpreter, OutcomeValue, TensorData},
        reference_math::ReferenceScalar,
        types::DType,
    };

    let module = common::kernels();
    let (m, h, e, k, f, tr) = (1usize, 4usize, 2usize, 4usize, 4usize, 1usize);
    let flight = 2usize;
    let p = m * k;
    let routing_words = constants::ROUTING_WORDS(p as u64) as usize;
    let seq = 1u64;
    let slot = (seq as usize) % flight;
    let mut step = vec![0i32; constants::STEP_WORDS as usize];
    step[constants::STEP_LOW as usize] = seq as u32 as i32;
    step[constants::STEP_HIGH as usize] = (seq >> 32) as u32 as i32;

    let normalized = vec![1.0f32, -0.5, 0.25, 0.75];
    let routes = vec![0i32, 1, 0, 1];
    // Choice 0: hit (routing_source=0, record=0) -> skipped by late=4 (keeps sentinel)
    // Choice 1: missed at route, landed to bank (routing_source=-1, record=1) -> computed by late=4
    // Choice 2: tier-held (routing_source=-2, record=-2) -> computed by late=4 from tier[0]
    // Choice 3: unsourced/CPU-sited (routing_source=-1, record=-1) -> skipped by late=4 (keeps sentinel)
    let sources = vec![
        0i32, 1, -2, -1, // SOURCE_RECORD
        -1, -1, -1, -1, // SOURCE_SITE
    ];
    let routing_sources = [0i32, -1, -2, -1];
    let mut routing = vec![0i32; flight * routing_words];
    for (c, &src) in routing_sources.iter().enumerate() {
        routing[slot * routing_words + constants::ROUTING_SOURCE(p as u64, c as u64) as usize] =
            src;
    }
    let expert_gate: Vec<f32> = (0..e * f * h).map(|i| 0.25 + 0.05 * (i as f32)).collect();
    let expert_up: Vec<f32> = (0..e * f * h).map(|i| -0.125 + 0.03 * (i as f32)).collect();
    let tier_gate: Vec<f32> = (0..tr * f * h).map(|i| 0.5 - 0.04 * (i as f32)).collect();
    let tier_up: Vec<f32> = (0..tr * f * h).map(|i| 0.3 + 0.02 * (i as f32)).collect();
    let sentinel = 7.5f32;
    let initial_product = vec![sentinel; m * k * f];

    let elements = [
        ("A", registry::dense(DType::F32)),
        ("EGW", registry::dense(DType::F32)),
        ("EUW", registry::dense(DType::F32)),
    ]
    .into_iter()
    .fold(ElementBindings::new(), |b, (n, t)| b.bind(n, t));

    let run = |entry_name: &str, late: Option<i32>| -> Vec<f32> {
        let logical = module
            .entry(module.entry_named(entry_name).unwrap(), &elements)
            .unwrap();
        let flt = |s: &[usize], v: &[f32]| {
            TensorData::dense(DType::F32, s.to_vec(), v.iter().map(|&x| f64::from(x)).collect())
        };
        let int = |s: &[usize], v: &[i32]| {
            TensorData::dense(DType::I32, s.to_vec(), v.iter().map(|&x| f64::from(x)).collect())
        };
        let mut interp = Interpreter::new(&logical);
        let mut args = vec![
            Arg::Tensor(interp.add_tensor(flt(&[m, h], &normalized))),
            Arg::Tensor(interp.add_tensor(int(&[m, k], &routes))),
            Arg::Tensor(interp.add_tensor(int(&[constants::SOURCE_ROWS as usize, m, k], &sources))),
            Arg::Tensor(interp.add_tensor(flt(&[e, f, h], &expert_gate))),
            Arg::Tensor(interp.add_tensor(flt(&[e, f, h], &expert_up))),
            Arg::Tensor(interp.add_tensor(flt(&[tr, f, h], &tier_gate))),
            Arg::Tensor(interp.add_tensor(flt(&[tr, f, h], &tier_up))),
            Arg::Scalar(ReferenceScalar::I32(0)),
            Arg::Tensor(interp.add_tensor(flt(&[0, 0], &[]))),
            Arg::Tensor(interp.add_tensor(flt(&[0, 0], &[]))),
            Arg::Tensor(interp.add_tensor(int(&[0, 0], &[]))),
        ];
        if let Some(late_val) = late {
            args.push(Arg::Tensor(interp.add_tensor(int(&[flight, routing_words], &routing))));
            args.push(Arg::Tensor(interp.add_tensor(int(&[step.len()], &step))));
            args.push(Arg::Scalar(ReferenceScalar::I32(late_val)));
            args.push(Arg::Tensor(interp.add_tensor(int(&[0, 0], &[]))));
            args.push(Arg::Tensor(interp.add_tensor(flt(&[m, k, f], &initial_product))));
        } else {
            args.push(Arg::Tensor(interp.add_tensor(int(&[0, 0], &[]))));
        }
        let outcome = interp.run(&args).unwrap();
        if let SourceTermination::Failed(failure) = outcome.termination() {
            panic!("{entry_name} failed: {failure:?}");
        }
        if late.is_some() {
            let input_arg = outcome.inputs().find(|i| i.ordinal() == 15).unwrap();
            let tensor = input_arg.tensor();
            (0..tensor.element_count()).map(|i| tensor.read(i).unwrap() as f32).collect()
        } else {
            let result_arg = outcome.results().next().unwrap();
            let OutcomeValue::Tensor(tensor) = result_arg.value() else {
                panic!("expected tensor result");
            };
            (0..tensor.element_count()).map(|i| tensor.read(i).unwrap() as f32).collect()
        }
    };

    let part = run("routed_gate_up_part", Some(4));
    let whole = run("routed_gate_up", None);
    // Choices 0 (hit) and 3 (record == -1) must keep sentinel; choices 1 and 2 must match routed_gate_up.
    assert_eq!(&part[0..f], &vec![sentinel; f][..], "late=4 must not touch hit choice 0");
    assert_eq!(&part[f..2 * f], &whole[f..2 * f], "late=4 must compute landed miss choice 1");
    assert_eq!(&part[2 * f..3 * f], &whole[2 * f..3 * f], "late=4 must compute tier-held choice 2");
    assert_eq!(&part[3 * f..4 * f], &vec![sentinel; f][..], "late=4 must not touch record==-1 choice 3");
}

/// Offline SPIR-V formation regression (#400): dynamic activation operand
/// recipes 1 (`nvfp4g16a4@rows16`), 2 (`nvfp4g16a4f@rows16`), and 3
/// (`mxfp8g32a8@rows16`) must form across dense and routed Vulkan entries on
/// every base Vulkan target (Wave32/Wave64, `MATRIX=0/1`,
/// `MAXIMAL_RECONVERGENCE=0/1`).
#[test]
fn vulkan_operand_recipes_form_across_targets() {
    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let recipes = [
        Element::named("nvfp4g16a4@rows16").unwrap(),
        Element::named("nvfp4g16a4f@rows16").unwrap(),
        Element::named("mxfp8g32a8@rows16").unwrap(),
    ];

    let make_req = |entry: &'static str, elements: &[(&str, Element)], statics: &[(&str, u64)]| {
        let mut statics_map: std::collections::BTreeMap<String, u64> =
            statics.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect();
        let defaults: &[&str] = match entry {
            "attention_output" | "attention_project" | "dense_expand" | "project_rows" | "readout_head_rows" => &["RHT"],
            "routed_experts" => &["GR", "UR", "DS", "DR", "RHT"],
            "routed_experts_up" => &["UR", "DS", "DR", "RHT"],
            "routed_expand" => &["GR", "UR", "SGS", "SUS", "RHT", "SRHT"],
            "routed_gate_up" => &["GR", "UR", "RHT"],
            "routed_down" => &["DS", "DR"],
            "routed_output" => &["DS", "DR", "SDS", "RHT", "SRHT"],
            _ => &[],
        };
        for &name in defaults {
            statics_map.entry(name.to_owned()).or_insert(0);
        }
        KernelRequest {
            backend: BackendName::Vulkan,
            entry,
            elements: elements.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect(),
            statics: statics_map,
        }
    };

    let mut requests = Vec::new();
    for weight in recipes {
        let is_nvfp4 = weight.name().starts_with("nvfp4");
        let s = u64::from(is_nvfp4);
        requests.push(make_req(
            dense_expand::Entry::NAME,
            &[("A", bf16), ("NW", f32_el), ("GW", weight), ("UW", weight)],
            &[("H", 256), ("PT", 1), ("NM", 256), ("F", 128), ("GS", s), ("US", s), ("LB", 0)],
        ));
        requests.push(make_req(
            dense_output::Entry::NAME,
            &[("A", bf16), ("DW", weight)],
            &[("H", 256), ("SN", 1), ("IN", 0), ("F", 128), ("DS", s)],
        ));
        requests.push(make_req(
            dense_up::Entry::NAME,
            &[("A", bf16), ("NW", f32_el), ("UW", weight)],
            &[("H", 256), ("F", 128), ("US", s)],
        ));
        requests.push(make_req(
            project_rows::Entry::NAME,
            &[("A", bf16), ("W", weight), ("Y", bf16)],
            &[("G", 1), ("K", 256), ("N", 128), ("WS", s)],
        ));
        requests.push(make_req(
            project_segments::Entry::NAME,
            &[("A", bf16), ("Y", bf16), ("W0", weight), ("W1", weight), ("W2", weight), ("W3", weight)],
            &[("K", 256), ("N0", 64), ("N1", 64), ("N2", 64), ("N3", 64), ("WS0", s), ("WS1", s), ("WS2", s), ("WS3", s)],
        ));
        requests.push(make_req(
            attention_project::Entry::NAME,
            &[("A", bf16), ("Y", bf16), ("IY", bf16), ("NW", f32_el), ("QW", weight), ("GW", weight), ("KW", weight), ("VW", weight), ("IQW", weight), ("IKW", weight)],
            &[("D", 256), ("PT", 1), ("NM", 256), ("Q", 128), ("GR", 0), ("K", 64), ("V", 64), ("IQ", 0), ("IK", 0), ("QS", s), ("GS", 0), ("KS", s), ("VS", s)],
        ));
        requests.push(make_req(
            attention_output::Entry::NAME,
            &[("A", bf16), ("OW", weight)],
            &[("D", 256), ("SN", 1), ("IN", 0), ("Q", 4), ("W", 64), ("OS", s)],
        ));
        requests.push(make_req(
            readout_head_rows::Entry::NAME,
            &[("A", bf16), ("NW", f32_el), ("OW", weight)],
            &[("V", 128), ("D", 256), ("PT", 1), ("NM", 256), ("WS", s)],
        ));
        requests.push(make_req(
            per_layer_gate::Entry::NAME,
            &[("A", bf16), ("GW", weight)],
            &[("D", 256), ("L", 2), ("P", 128), ("GS", s)],
        ));
        requests.push(make_req(
            routed_experts::Entry::NAME,
            &[("A", bf16), ("EGW", weight), ("EUW", weight), ("EDW", weight)],
            &[("H", 256), ("F", 128), ("GS", s), ("US", s), ("LB", 0)],
        ));
        requests.push(make_req(
            routed_experts_up::Entry::NAME,
            &[("A", bf16), ("EUW", weight), ("EDW", weight)],
            &[("H", 256), ("F", 256), ("US", s), ("RHT", u64::from(!is_nvfp4))],
        ));
        requests.push(make_req(
            routed_expand::Entry::NAME,
            &[("A", bf16), ("EGW", weight), ("EUW", weight), ("SGW", weight), ("SUW", weight)],
            &[("H", 256), ("K", 4), ("F", 128), ("S", 128), ("GS", s), ("US", s)],
        ));
        requests.push(make_req(
            routed_gate_up::Entry::NAME,
            &[("A", bf16), ("EGW", weight), ("EUW", weight)],
            &[("H", 256), ("K", 4), ("F", 128), ("GS", s), ("US", s), ("LB", 0)],
        ));
        requests.push(make_req(
            routed_down::Entry::NAME,
            &[("A", bf16), ("R", f32_el), ("EDW", weight)],
            &[("H", 256), ("K", 4), ("F", 128)],
        ));
        requests.push(make_req(
            routed_output::Entry::NAME,
            &[("A", bf16), ("NW", f32_el), ("EDW", weight), ("SDW", weight)],
            &[("H", 256), ("SN", 1), ("IN", 0), ("K", 4), ("F", 128), ("S", 128)],
        ));
    }

    let results = form_requests_on_bases(&module, &toolchain, &InProcess, &requests, &Progress::default());
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(req, res)| res.err().map(|err| format!("{req}: {err}")))
        .collect();
    assert!(
        failed.is_empty(),
        "Vulkan operand recipe formation failures across Wave32/Wave64/MATRIX/MAXIMAL_RECONVERGENCE:\n{failed:#?}"
    );
}

#[test]
fn vulkan_attention_prefill_vector_parts_scales_scratch_and_forms() {
    let bf16 = Element::bf16();
    let implementation =
        seismic::generated::native_implementation_for_backend::<attention_prefill::Entry>(
            BackendName::Vulkan,
        )
        .unwrap()
        .expect("attention_prefill has a Vulkan implementation");
    // AMD Radeon Pro W7800 32 GB RADV: 70 CUs, 64 KiB shared memory per group.
    let w7800 = OverrideDevice {
        backend: BackendName::Vulkan,
        overrides: &[("units", 70), ("shared_bytes_per_group", 65_536)],
    };
    let at_w7800 = implementation.at_device(&w7800);
    let vector_launch = at_w7800
        .launches
        .iter()
        .find(|l| l.kernel == "attention_prefill_vector")
        .expect("Vulkan attention_prefill has attention_prefill_vector launch");
    let partials_scratch = at_w7800
        .scratch
        .iter()
        .find(|s| s.name == "partials")
        .expect("Vulkan attention_prefill has partials scratch");
    let statistics_scratch = at_w7800
        .scratch
        .iter()
        .find(|s| s.name == "statistics")
        .expect("Vulkan attention_prefill has statistics scratch");

    let eval_at = |statics: &[(&str, u64)], m: u64| {
        let mut all_dims = Vec::with_capacity(statics.len() + 5);
        all_dims.extend_from_slice(&[("M", m), ("T", 4096), ("R", 1), ("BR", 1), ("TS", 0)]);
        all_dims.extend_from_slice(statics);
        let resolved = attention_prefill::Entry::contract_default_params(
            BackendName::Vulkan,
            Some(&w7800),
            &[("A", bf16)],
            &all_dims,
        )
        .expect("default specialization resolves");
        let dims = |name: &str| all_dims.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
        let params = |name: &str| resolved.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
        let vector_parts = vector_launch.groups[1].evaluate(&dims, &params).unwrap();
        let partials_bytes = partials_scratch.bytes.evaluate(&dims, &params).unwrap();
        let statistics_bytes = statistics_scratch.bytes.evaluate(&dims, &params).unwrap();
        // Also verify contract_sizing matches CheckedModule partials + statistics
        // (inactive `when MATRIX == 1` scratch slots are 1-byte placeholders).
        let sizing = attention_prefill::Entry::contract_sizing(
            BackendName::Vulkan,
            Some(&w7800),
            &[("A", bf16)],
            &all_dims,
            &resolved,
        )
        .expect("contract_sizing succeeds");
        let active_scratch: Vec<u64> = sizing
            .scratch
            .iter()
            .map(|s| s.bytes)
            .filter(|&b| b > 1)
            .collect();
        assert_eq!(
            active_scratch,
            vec![partials_bytes, statistics_bytes],
            "contract_sizing active scratch must match partials + statistics for MATRIX=0"
        );
        (resolved, vector_parts, partials_bytes, statistics_bytes)
    };
    let param_of = |params: &[(&str, u64)], name: &str| {
        params.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
    };

    // DeepSeek V4.1 (`AB = 0`) and GLM-5-Next (`AB = 1`): KV=1, G=64, W=512, VK=1, KS=0.
    // Both select MATRIX = 0, SLICES = 32, PARTS = 128 on 70-CU W7800.
    for (label, ab, ro, sk) in [("deepseek41", 0u64, 1u64, 1u64), ("glm5-next", 1u64, 0u64, 0u64)] {
        let statics = [
            ("KV", 1u64),
            ("G", 64),
            ("P", 32),
            ("S", 448),
            ("I", 0),
            ("U", 0),
            ("F", 1),
            ("NQ", 0),
            ("N", 1),
            ("NV", 0),
            ("B", 0),
            ("SK", sk),
            ("RA", 0),
            ("RT", 0),
            ("RO", ro),
            ("VK", 1),
            ("KR", 0),
            ("AB", ab),
            ("KS", 0),
        ];
        let (spec_m1, vp_m1, partials_m1, stats_m1) = eval_at(&statics, 1);
        assert_eq!(param_of(&spec_m1, "MATRIX"), Some(0), "{label}: MATRIX=0 default");
        assert_eq!(param_of(&spec_m1, "SLICES"), Some(32), "{label}: SLICES=32 default");
        assert_eq!(param_of(&spec_m1, "PARTS"), Some(128), "{label}: PARTS=128 default");
        assert_eq!(vp_m1, 4, "{label} M=1: VECTOR_PARTS = ceil(128 / (1 * 32)) = 4");
        assert_eq!(partials_m1, 4 * 1 * 64 * 512 * 4, "{label} M=1 partials");
        assert_eq!(stats_m1, 4 * 1 * 64 * 8, "{label} M=1 statistics");

        let (_, vp_m4, partials_m4, _) = eval_at(&statics, 4);
        assert_eq!(vp_m4, 1, "{label} M=4: VECTOR_PARTS = ceil(128 / (4 * 32)) = 1");
        assert_eq!(partials_m4, 4 * 64 * 512 * 4, "{label} M=4 partials");

        let (_, vp_m512, partials_m512, stats_m512) = eval_at(&statics, 512);
        assert_eq!(vp_m512, 1, "{label} M=512: VECTOR_PARTS = 1");
        assert_eq!(
            partials_m512,
            64 << 20,
            "{label} M=512 partials must be 64 MiB (not 8 GiB)"
        );
        assert_eq!(stats_m512, 256 << 10, "{label} M=512 statistics must be 256 KiB");
    }

    // Small head group (SLICES = 1): KV=1, G=4, W=128, VK=1, KS=0 -> PARTS=128 on W7800.
    let small_statics = [
        ("KV", 1u64),
        ("G", 4),
        ("P", 32),
        ("S", 64),
        ("I", 0),
        ("U", 0),
        ("F", 1),
        ("NQ", 0),
        ("N", 1),
        ("NV", 0),
        ("B", 0),
        ("SK", 0),
        ("RA", 0),
        ("RT", 0),
        ("RO", 0),
        ("VK", 1),
        ("KR", 0),
        ("AB", 0),
        ("KS", 0),
    ];
    let (spec_small, vp_small_m1, _, _) = eval_at(&small_statics, 1);
    assert_eq!(param_of(&spec_small, "SLICES"), Some(1));
    assert_eq!(vp_small_m1, 128);
    assert_eq!(eval_at(&small_statics, 64).1, 2);
    assert_eq!(eval_at(&small_statics, 512).1, 1);

    // Form Vulkan SPIR-V for both deepseek41 (AB=0, RO=1, SK=1) and glm5-next (AB=1).
    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let requests: Vec<KernelRequest> = [(0u64, 1u64, 1u64), (1u64, 0u64, 0u64)]
        .into_iter()
        .map(|(ab, ro, sk)| {
            let values = [
                ("KV", 1u64),
                ("G", 64),
                ("P", 32),
                ("S", 448),
                ("I", 0),
                ("U", 0),
                ("F", 1),
                ("NQ", 0),
                ("N", 1),
                ("NV", 0),
                ("B", 0),
                ("SK", sk),
                ("RA", 0),
                ("RT", 0),
                ("RO", ro),
                ("VK", 1),
                ("KR", 0),
                ("AB", ab),
                ("KS", 0),
            ];
            let statics = implementation
                .statics
                .iter()
                .map(|name| {
                    let (_, v) = values
                        .iter()
                        .find(|(k, _)| k == name)
                        .unwrap_or_else(|| panic!("missing static `{name}`"));
                    (name.clone(), *v)
                })
                .collect();
            KernelRequest {
                backend: BackendName::Vulkan,
                entry: attention_prefill::Entry::NAME,
                elements: [("A".to_owned(), bf16)].into_iter().collect(),
                statics,
            }
        })
        .collect();
    let results = form_requests(&module, &toolchain, &InProcess, &requests, &Progress::default());
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(req, res)| res.err().map(|err| format!("{req}: {err}")))
        .collect();
    assert!(
        failed.is_empty(),
        "Vulkan attention_prefill VECTOR_PARTS formation failures: {failed:#?}"
    );
}
