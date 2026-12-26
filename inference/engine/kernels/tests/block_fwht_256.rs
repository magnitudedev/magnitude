//! Exact bit-for-bit golden vector tests, BF16/F16 rotation-only parity tests,
//! grouped prefill (`routed_experts_up` RHT=1) parity tests, and split
//! early-hit / late-miss poisoned-hit zero-double-transform tests for
//! `block_fwht_256` (`rht256`) across CPU and GPU backends.

mod declared;

use magnitude_kernels::cpu_library::cpu::lib::core::rht;
use magnitude_kernels::{block_fwht_256, constants, routed_experts, routed_experts_up, routed_group};
use seismic_lang::{registry, types::DType};

const GOLDEN_SEED: u64 = 0x517C_C1B7_2722_0A95;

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
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        DType::BF16 => raw
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16))
            .collect(),
        DType::F16 => raw
            .chunks_exact(2)
            .map(|b| registry::f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())))
            .collect(),
        other => panic!("unsupported element {other:?}"),
    }
}

fn run_fwht(
    device: &seismic::Device,
    dtype: DType,
    rows: usize,
    width: usize,
    input: &[f32],
    seed: u64,
    layer: u32,
    role: u32,
    block_offset: u32,
) -> Vec<f32> {
    let charges = seismic::Charges::tally(device);
    let entry = block_fwht_256::native_entry_with(block_fwht_256::Elements { A: element(dtype) });
    let kernel = declared::prepared(device, &entry, &seismic::NativeSpecialization::default()).unwrap();
    let in_t = tensor(device, dtype, &[rows as u64, width as u64], input);
    let mut out_t = tensor(device, dtype, &[rows as u64, width as u64], &vec![0.0; rows * width]);
    kernel
        .call(
            &charges,
            block_fwht_256::Args {
                input: &in_t,
                seed,
                layer,
                role,
                block_offset,
                result: &mut out_t,
            },
        )
        .unwrap();
    read_floats(dtype, &out_t)
}

fn cpu_ref_fwht(
    dtype: DType,
    rows: usize,
    width: usize,
    input: &[f32],
    seed: u64,
    layer: u32,
    role: u32,
    block_offset: u32,
) -> Vec<f32> {
    let mut out = input.to_vec();
    for v in &mut out {
        *v = match dtype {
            DType::F32 => *v,
            DType::BF16 => registry::bf16_round(*v),
            DType::F16 => registry::f16_round(*v),
            _ => unreachable!(),
        };
    }
    for r in 0..rows {
        rht::transform_row_f32(&mut out[r * width..(r + 1) * width], seed, layer, role, block_offset);
    }
    for v in &mut out {
        *v = match dtype {
            DType::F32 => *v,
            DType::BF16 => registry::bf16_round(*v),
            DType::F16 => registry::f16_round(*v),
            _ => unreachable!(),
        };
    }
    out
}

fn pattern(count: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..count)
        .map(|_| {
            s = rht::splitmix64(s);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        })
        .collect()
}

fn matmul_nt(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += f64::from(x[r * k + i]) * f64::from(w[c * k + i]);
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

#[test]
fn golden_fwht_vectors_bit_for_bit_cpu_and_gpu() {
    // 1. Exact SplitMix64 sign samples from golden_fwht_vectors.json.
    let sign_samples: [(u32, u32, u32, u8, f32); 6] = [
        (0, rht::ROLE_UP, 0, 0, -1.0),
        (0, rht::ROLE_UP, 0, 1, -1.0),
        (0, rht::ROLE_UP, 0, 255, -1.0),
        (0, rht::ROLE_DOWN, 0, 0, -1.0),
        (13, rht::ROLE_UP, 7, 42, 1.0),
        (31, rht::ROLE_DOWN, 15, 199, 1.0),
    ];
    for (layer, role, block_idx, lane, expected) in sign_samples {
        assert_eq!(
            rht::sign(GOLDEN_SEED, layer, role, block_idx, lane),
            expected,
            "sign mismatch at layer={layer} role={role} block={block_idx} lane={lane}"
        );
    }

    // 2. Exact impulse responses from golden_fwht_vectors.json (checked bit-for-bit on every device).
    let impulses: [(usize, f32, u32, u32, u32, [f32; 16], [f32; 16]); 3] = [
        (
            0,
            1.0,
            0,
            rht::ROLE_UP,
            0,
            [-0.0625; 16],
            [-0.0625; 16],
        ),
        (
            17,
            -3.5,
            2,
            rht::ROLE_DOWN,
            3,
            [
                -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875,
                -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875,
            ],
            [
                0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875,
                0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875,
            ],
        ),
        (
            255,
            8.0,
            5,
            rht::ROLE_UP,
            11,
            [
                0.5, -0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5,
                -0.5, 0.5, 0.5, -0.5, 0.5, -0.5, -0.5, 0.5,
            ],
            [
                0.5, -0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5,
                -0.5, 0.5, 0.5, -0.5, 0.5, -0.5, -0.5, 0.5,
            ],
        ),
    ];

    let devices = seismic_native_tests::every_device();
    assert!(!devices.is_empty(), "expected at least one Seismic device");

    for device in &devices {
        for (lane, amp, layer, role, block_offset, exp_first, exp_last) in &impulses {
            let mut x = vec![0.0f32; 256];
            x[*lane] = *amp;
            let y = run_fwht(device, DType::F32, 1, 256, &x, GOLDEN_SEED, *layer, *role, *block_offset);
            let y_ref = cpu_ref_fwht(DType::F32, 1, 256, &x, GOLDEN_SEED, *layer, *role, *block_offset);
            for i in 0..256 {
                assert_eq!(
                    y[i].to_bits(),
                    y_ref[i].to_bits(),
                    "device {:?} bit mismatch vs CPU ref at impulse lane={lane} i={i}",
                    device.backend()
                );
                assert_eq!(y[i].abs(), amp.abs() / 16.0, "flat magnitude violated at i={i}");
            }
            for i in 0..16 {
                assert_eq!(y[i].to_bits(), exp_first[i].to_bits(), "first_16 mismatch at i={i}");
                assert_eq!(y[240 + i].to_bits(), exp_last[i].to_bits(), "last_16 mismatch at i={i}");
            }
        }

        // 3. Block-offset consistency: multi-block slice == single-block with block_offset.
        let x_multi = pattern(2 * 1024, 12345);
        let y_multi = run_fwht(device, DType::F32, 2, 1024, &x_multi, GOLDEN_SEED, 4, rht::ROLE_UP, 0);
        let y_multi_ref = cpu_ref_fwht(DType::F32, 2, 1024, &x_multi, GOLDEN_SEED, 4, rht::ROLE_UP, 0);
        for (i, (&got, &want)) in y_multi.iter().zip(&y_multi_ref).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "multi-block bit mismatch on {:?} at {i}",
                device.backend()
            );
        }
        for blk in 0..4u32 {
            let mut slice = Vec::with_capacity(2 * 256);
            for r in 0..2 {
                let start = r * 1024 + (blk as usize) * 256;
                slice.extend_from_slice(&x_multi[start..start + 256]);
            }
            let y_single = run_fwht(device, DType::F32, 2, 256, &slice, GOLDEN_SEED, 4, rht::ROLE_UP, blk);
            for r in 0..2 {
                for j in 0..256 {
                    let a = y_multi[r * 1024 + (blk as usize) * 256 + j];
                    let b = y_single[r * 256 + j];
                    assert_eq!(a.to_bits(), b.to_bits(), "block_offset={blk} mismatch at ({r}, {j})");
                }
            }
        }

        // 4. Heterogeneous block scales [1e-3, 1.0, 50.0, 1e-1] + orthogonality.
        let scales = [1e-3f32, 1.0, 50.0, 1e-1];
        let mut x_het = pattern(4 * 1024, 999);
        for r in 0..4 {
            for blk in 0..4 {
                for j in 0..256 {
                    x_het[r * 1024 + blk * 256 + j] *= scales[blk];
                }
            }
        }
        let w_het = pattern(6 * 1024, 1999);
        let x_rot = run_fwht(device, DType::F32, 4, 1024, &x_het, GOLDEN_SEED, 7, rht::ROLE_DOWN, 0);
        let w_rot = run_fwht(device, DType::F32, 6, 1024, &w_het, GOLDEN_SEED, 7, rht::ROLE_DOWN, 0);
        let ref_out = matmul_nt(&x_het, &w_het, 4, 6, 1024);
        let rot_out = matmul_nt(&x_rot, &w_rot, 4, 6, 1024);
        let num: f64 = rot_out.iter().zip(&ref_out).map(|(&a, &b)| f64::from(a - b).powi(2)).sum();
        let den: f64 = ref_out.iter().map(|&b| f64::from(b).powi(2)).sum();
        let rel_l2 = (num / den).sqrt();
        assert!(
            rel_l2 < 1e-5,
            "heterogeneous FP32 dot parity failed on {:?}: rel_l2={rel_l2}",
            device.backend()
        );
    }
}

#[test]
fn rotation_only_bf16_and_f16_parity_ordinary_and_adverse() {
    let devices = seismic_native_tests::every_device();
    for device in &devices {
        for adverse in [false, true] {
            let m = 8;
            let n = 16;
            let k = 1024;
            let mut x = pattern(m * k, if adverse { 4001 } else { 3001 });
            let mut w: Vec<f32> = pattern(n * k, if adverse { 4002 } else { 3002 })
                .into_iter()
                .map(|v| v * 0.05)
                .collect();
            if adverse {
                for r in 0..m {
                    for blk in 0..(k / 256) {
                        x[r * k + blk * 256] *= 100.0;
                        x[r * k + blk * 256 + 17] *= -80.0;
                    }
                }
                for c in 0..n {
                    for blk in 0..(k / 256) {
                        w[c * k + blk * 256 + 3] *= 20.0;
                    }
                }
            }
            let ref_out = matmul_nt(&x, &w, m, n, k);
            let ref_norm = ref_out.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();

            for (dtype, max_rel_l2) in [
                (DType::F32, 1e-5),
                (DType::F16, 2e-3),
                (DType::BF16, 1.5e-2),
            ] {
                let xr = run_fwht(device, dtype, m, k, &x, GOLDEN_SEED, 1, rht::ROLE_UP, 0);
                let wr = run_fwht(device, dtype, n, k, &w, GOLDEN_SEED, 1, rht::ROLE_UP, 0);
                let xr_ref = cpu_ref_fwht(dtype, m, k, &x, GOLDEN_SEED, 1, rht::ROLE_UP, 0);
                assert!(
                    xr.iter().all(|v| v.is_finite()) && wr.iter().all(|v| v.is_finite()),
                    "non-finite values in {dtype:?} (adverse={adverse}) on {:?}",
                    device.backend()
                );
                for (i, (&got, &want)) in xr.iter().zip(&xr_ref).enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{dtype:?} bit mismatch vs CPU ref on {:?} at {i}",
                        device.backend()
                    );
                }
                let rot_out = matmul_nt(&xr, &wr, m, n, k);
                let err_norm = rot_out
                    .iter()
                    .zip(&ref_out)
                    .map(|(&a, &b)| f64::from(a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let rel_l2 = err_norm / ref_norm;
                assert!(
                    rel_l2 < max_rel_l2,
                    "rotation parity {dtype:?} (adverse={adverse}) on {:?}: rel_l2={rel_l2} >= {max_rel_l2}",
                    device.backend()
                );
            }
        }
    }
}

#[test]
fn routed_experts_up_rht256_parity_cpu_and_gpu() {
    let m = 6usize;
    let h = 256usize;
    let f = 256usize;
    let e = 4usize;
    let k = 2usize;
    let tile = 32usize;
    let blocks = m * k;
    let layer = 3u32;

    let x = pattern(m * h, 7001);
    let w_up: Vec<f32> = pattern(e * f * h, 7002).into_iter().map(|v| v * 0.08).collect();
    let w_down: Vec<f32> = pattern(e * h * f, 7003).into_iter().map(|v| v * 0.08).collect();
    let routes: Vec<i32> = (0..m * k).map(|i| ((i * 3 + 1) % e) as i32).collect();

    // Rotate weights: W_up' = block_fwht_256(W_up, ROLE_UP), W_down' = block_fwht_256(W_down, ROLE_DOWN).
    let w_up_rot = cpu_ref_fwht(DType::BF16, e * f, h, &w_up, GOLDEN_SEED, layer, rht::ROLE_UP, 0);
    let w_down_rot = cpu_ref_fwht(DType::BF16, e * h, f, &w_down, GOLDEN_SEED, layer, rht::ROLE_DOWN, 0);

    for device in seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(&device);
        let bf16 = seismic::Element::bf16();

        // Group routes.
        let group_entry = routed_group::native_entry();
        let group_spec = if device.backend() == seismic::BackendName::Cpu {
            seismic::NativeSpecialization::new()
        } else {
            seismic::NativeSpecialization::new()
                .with_static("E", e as u64)
                .with_static("K", k as u64)
        };
        let group_kernel = declared::prepared(&device, &group_entry, &group_spec).unwrap();
        let first = i32_tensor(&device, &[1], &[0]);
        let rows_t = i32_tensor(&device, &[1], &[m as i32]);
        let routes_t = i32_tensor(&device, &[m as u64, k as u64], &routes);
        let mut counts = i32_tensor(&device, &[e as u64], &vec![0; e]);
        let mut order = i32_tensor(&device, &[blocks as u64, tile as u64], &vec![-1; blocks * tile]);
        let mut inverse = i32_tensor(&device, &[m as u64, k as u64], &vec![0; m * k]);
        let mut block_experts = i32_tensor(&device, &[blocks as u64], &vec![0; blocks]);
        let mut used = i32_tensor(&device, &[1], &[0]);
        group_kernel
            .call(
                &charges,
                routed_group::Args {
                    first: &first,
                    rows: &rows_t,
                    routes: &routes_t,
                    counts: &mut counts,
                    order: &mut order,
                    inverse: &mut inverse,
                    blocks: &mut block_experts,
                    used: &mut used,
                },
            )
            .unwrap();

        let map = i32_tensor(&device, &[0, constants::MAP_WORDS], &[]);
        let step = i32_tensor(&device, &[0], &[]);
        let no_scale = tensor(&device, DType::F32, &[0, 0], &[]);
        let chunk_div = i32_tensor(&device, &[0, 1], &[]);

        let run_case = |norm_vals: &[f32], up_vals: &[f32], down_vals: &[f32], rht_on: bool| {
            let entry = routed_experts_up::native_entry_with(routed_experts_up::Elements {
                A: bf16,
                EUW: bf16,
                EDW: bf16,
            });
            let spec = if device.backend() == seismic::BackendName::Cpu {
                seismic::NativeSpecialization::new()
            } else {
                let mut s = seismic::NativeSpecialization::new()
                    .with_static("H", h as u64)
                    .with_static("F", f as u64)
                    .with_static("US", 0)
                    .with_static("UR", 0)
                    .with_static("DS", 0)
                    .with_static("DR", 0)
                    .with_static("RHT", u64::from(rht_on));
                if device.backend() == seismic::BackendName::Metal {
                    s = s.with_static("T", tile as u64);
                }
                if device.backend() == seismic::BackendName::Cuda {
                    s = s.with_static("CD", 1);
                }
                s
            };
            let kernel = declared::prepared(&device, &entry, &spec).unwrap();
            let norm_t = tensor(&device, DType::BF16, &[m as u64, h as u64], norm_vals);
            let up_t = tensor(&device, DType::BF16, &[e as u64, f as u64, h as u64], up_vals);
            let down_t = tensor(&device, DType::BF16, &[e as u64, h as u64, f as u64], down_vals);
            let rht_t = i32_tensor(&device, &[0, u64::from(rht_on)], &[]);
            let out = kernel
                .call(
                    &charges,
                    routed_experts_up::Args {
                        first: &first,
                        rows: &rows_t,
                        normalized: &norm_t,
                        order: &order,
                        blocks: &block_experts,
                        used: &used,
                        expert_up: &up_t,
                        expert_down: &down_t,
                        map: &map,
                        step: &step,
                        records_up: &up_t,
                        records_down: &down_t,
                        up_scale: &no_scale,
                        down_scale: &no_scale,
                        activation: 2, // ReLU^2
                        chunk_div: &chunk_div,
                        rht: &rht_t,
                        rht_seed: if rht_on { GOLDEN_SEED } else { 0 },
                        rht_layer: if rht_on { layer } else { 0 },
                    },
                )
                .unwrap()
                .value;
            read_floats(DType::BF16, &out)
        };

        let x_rot = run_fwht(&device, DType::BF16, m, h, &x, GOLDEN_SEED, layer, rht::ROLE_UP, 0);
        let canon = run_case(&x, &w_up, &w_down, false);
        let rotated = run_case(&x_rot, &w_up_rot, &w_down_rot, true);

        let used_blocks = i32::from_le_bytes(used.read_to_host().unwrap()[..4].try_into().unwrap()) as usize;
        let order_host: Vec<i32> = order
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for b in 0..used_blocks {
            for t in 0..tile {
                if order_host[b * tile + t] >= 0 {
                    let base = (b * tile + t) * h;
                    for c in 0..h {
                        let a = f64::from(rotated[base + c]);
                        let r = f64::from(canon[base + c]);
                        sq_err += (a - r).powi(2);
                        sq_ref += r.powi(2);
                    }
                }
            }
        }
        let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
        assert!(
            rel_l2 < 2.5e-2,
            "routed_experts_up RHT=1 parity failed on {:?}: rel_l2={rel_l2}",
            device.backend()
        );
    }
}

#[test]
fn routed_experts_up_rht256_large_grid_exceeds_65535_blocks_x_tile() {
    // Regression test for issue #574: when `B * T > 65535` (e.g. `B = 2050, T = 32`
    // -> `B * T = 65600 > 65535`), launching `routed_experts_up_rht` with `B * T` on
    // grid axis Y exceeds `maxComputeWorkGroupCount.y` / `maxGridSize.y == 65535` on
    // Vulkan and CUDA. Splitting `(B, T)` across axes Y and Z keeps all axes within
    // limits and preserves exact `block * T + tile_row` indexing past 65535.
    let m = 6usize;
    let h = 256usize;
    let f = 256usize;
    let e = 4usize;
    let tile = 32usize;
    let blocks = 2050usize;
    assert!(blocks * tile > 65_535);
    let layer = 3u32;

    let x = pattern(m * h, 7101);
    let w_up: Vec<f32> = pattern(e * f * h, 7102).into_iter().map(|v| v * 0.08).collect();
    let w_down: Vec<f32> = pattern(e * h * f, 7103).into_iter().map(|v| v * 0.08).collect();
    let w_up_rot = cpu_ref_fwht(DType::BF16, e * f, h, &w_up, GOLDEN_SEED, layer, rht::ROLE_UP, 0);
    let w_down_rot = cpu_ref_fwht(DType::BF16, e * h, f, &w_down, GOLDEN_SEED, layer, rht::ROLE_DOWN, 0);

    for device in seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(&device);
        let bf16 = seismic::Element::bf16();
        let is_cpu = device.backend() == seismic::BackendName::Cpu;
        let used_blocks = if is_cpu { 4usize } else { blocks };

        let mut order_host = vec![-1i32; blocks * tile];
        let mut block_experts_host = vec![0i32; blocks];
        let blocks_per_expert = blocks.div_ceil(e);
        for b in 0..used_blocks {
            block_experts_host[b] = (b / blocks_per_expert) as i32;
            for t in 0..tile {
                order_host[b * tile + t] = ((b + t) % m) as i32;
            }
        }

        let first = i32_tensor(&device, &[1], &[0]);
        let rows_t = i32_tensor(&device, &[1], &[m as i32]);
        let order = i32_tensor(&device, &[blocks as u64, tile as u64], &order_host);
        let block_experts = i32_tensor(&device, &[blocks as u64], &block_experts_host);
        let used = i32_tensor(&device, &[1], &[used_blocks as i32]);
        let map = i32_tensor(&device, &[0, constants::MAP_WORDS], &[]);
        let step = i32_tensor(&device, &[0], &[]);
        let no_scale = tensor(&device, DType::F32, &[0, 0], &[]);

        let cds: &[u64] = if device.backend() == seismic::BackendName::Cuda {
            &[1, 2]
        } else {
            &[1]
        };

        let x_rot = run_fwht(&device, DType::BF16, m, h, &x, GOLDEN_SEED, layer, rht::ROLE_UP, 0);

        for &cd in cds {
            let chunk_div = i32_tensor(&device, &[0, cd], &[]);
            let run_case = |norm_vals: &[f32], up_vals: &[f32], down_vals: &[f32], rht_on: bool| {
                let entry = routed_experts_up::native_entry_with(routed_experts_up::Elements {
                    A: bf16,
                    EUW: bf16,
                    EDW: bf16,
                });
                let spec = if is_cpu {
                    seismic::NativeSpecialization::new()
                } else {
                    let mut s = seismic::NativeSpecialization::new()
                        .with_static("H", h as u64)
                        .with_static("F", f as u64)
                        .with_static("US", 0)
                        .with_static("UR", 0)
                        .with_static("DS", 0)
                        .with_static("DR", 0)
                        .with_static("RHT", u64::from(rht_on));
                    if device.backend() == seismic::BackendName::Metal {
                        s = s.with_static("T", tile as u64);
                    }
                    if device.backend() == seismic::BackendName::Cuda {
                        s = s.with_static("CD", cd);
                    }
                    s
                };
                let kernel = declared::prepared(&device, &entry, &spec).unwrap();
                let norm_t = tensor(&device, DType::BF16, &[m as u64, h as u64], norm_vals);
                let up_t = tensor(&device, DType::BF16, &[e as u64, f as u64, h as u64], up_vals);
                let down_t = tensor(&device, DType::BF16, &[e as u64, h as u64, f as u64], down_vals);
                let rht_t = i32_tensor(&device, &[0, u64::from(rht_on)], &[]);
                let out = kernel
                    .call(
                        &charges,
                        routed_experts_up::Args {
                            first: &first,
                            rows: &rows_t,
                            normalized: &norm_t,
                            order: &order,
                            blocks: &block_experts,
                            used: &used,
                            expert_up: &up_t,
                            expert_down: &down_t,
                            map: &map,
                            step: &step,
                            records_up: &up_t,
                            records_down: &down_t,
                            up_scale: &no_scale,
                            down_scale: &no_scale,
                            activation: 2, // ReLU^2
                            chunk_div: &chunk_div,
                            rht: &rht_t,
                            rht_seed: if rht_on { GOLDEN_SEED } else { 0 },
                            rht_layer: if rht_on { layer } else { 0 },
                        },
                    )
                    .unwrap()
                    .value;
                read_floats(DType::BF16, &out)
            };

            let canon = run_case(&x, &w_up, &w_down, false);
            let rotated = run_case(&x_rot, &w_up_rot, &w_down_rot, true);

            let check_blocks: &[usize] = if is_cpu {
                &[0, 1, 2, 3]
            } else {
                // Covers start, CD=2 chunk boundary (1024/1025), and tail past 65535 (`2049 * 32 + 31 = 65599`).
                &[0, 1, 1024, 1025, 2048, 2049]
            };
            let mut sq_err = 0.0f64;
            let mut sq_ref = 0.0f64;
            for &b in check_blocks {
                for t in 0..tile {
                    let base = (b * tile + t) * h;
                    for c in 0..h {
                        let a = f64::from(rotated[base + c]);
                        let r = f64::from(canon[base + c]);
                        assert!(
                            a.is_finite(),
                            "non-finite output at block={b} tile_row={t} col={c} cd={cd} on {:?}",
                            device.backend()
                        );
                        sq_err += (a - r).powi(2);
                        sq_ref += r.powi(2);
                    }
                }
            }
            let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
            assert!(
                rel_l2 < 2.5e-2,
                "routed_experts_up RHT=1 large grid (B={blocks}, T={tile}, CD={cd}) parity failed on {:?}: rel_l2={rel_l2}",
                device.backend()
            );
        }
    }
}

#[test]
fn streamed_split_hit_miss_poisoned_hits_zero_double_transform() {
    // Models the exact `up_and_down_project` split early-hit / late-miss invariant:
    // - `product` holds immutable canonical activations;
    // - `product_rht` is written from `product` on pass 1 (hits) and pass 2 (misses);
    // - poisoning `product_rht` retained hit rows between pass 1 and pass 2 proves
    //   pass 2 reads canonical `product` and NEVER double-transforms `product_rht`.
    let rows = 4usize; // e.g. M=2, K=2: rows 0,2 are early hits; rows 1,3 are late misses
    let width = 256usize;
    let layer = 5u32;

    let hit_vals = pattern(rows * width, 8001);
    let miss_vals = pattern(rows * width, 8002);

    // Reference: single transform of the complete canonical product (hits in 0,2; misses in 1,3).
    let mut expected_canonical = vec![0.0f32; rows * width];
    for r in [0usize, 2] {
        expected_canonical[r * width..(r + 1) * width]
            .copy_from_slice(&hit_vals[r * width..(r + 1) * width]);
    }
    for r in [1usize, 3] {
        expected_canonical[r * width..(r + 1) * width]
            .copy_from_slice(&miss_vals[r * width..(r + 1) * width]);
    }
    let expected_rht = cpu_ref_fwht(
        DType::BF16,
        rows,
        width,
        &expected_canonical,
        GOLDEN_SEED,
        layer,
        rht::ROLE_DOWN,
        0,
    );

    for device in seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(&device);
        let entry = block_fwht_256::native_entry_with(block_fwht_256::Elements {
            A: element(DType::BF16),
        });
        let kernel =
            declared::prepared(&device, &entry, &seismic::NativeSpecialization::default()).unwrap();

        // Pass 1: early hits written to canonical `product`; miss slots still uninitialized/poisoned.
        let mut product_host = vec![999.0f32; rows * width];
        for r in [0usize, 2] {
            product_host[r * width..(r + 1) * width]
                .copy_from_slice(&hit_vals[r * width..(r + 1) * width]);
        }
        let product_p1 = tensor(&device, DType::BF16, &[rows as u64, width as u64], &product_host);
        let mut product_rht =
            tensor(&device, DType::BF16, &[rows as u64, width as u64], &vec![0.0; rows * width]);
        kernel
            .call(
                &charges,
                block_fwht_256::Args {
                    input: &product_p1,
                    seed: GOLDEN_SEED,
                    layer,
                    role: rht::ROLE_DOWN,
                    block_offset: 0,
                    result: &mut product_rht,
                },
            )
            .unwrap();
        let pass1_out = read_floats(DType::BF16, &product_rht);
        // Retained early hits match expected 1x-rotated output.
        for r in [0usize, 2] {
            for j in 0..width {
                assert_eq!(
                    pass1_out[r * width + j].to_bits(),
                    expected_rht[r * width + j].to_bits(),
                    "pass 1 hit row {r} col {j} mismatch on {:?}",
                    device.backend()
                );
            }
        }

        // Poison retained hit rows in `product_rht` before pass 2 to prove pass 2 never reads `product_rht`.
        let mut poisoned_rht = pass1_out;
        for r in [0usize, 2] {
            for j in 0..width {
                poisoned_rht[r * width + j] = f32::NAN;
            }
        }
        let mut product_rht_p2 =
            tensor(&device, DType::BF16, &[rows as u64, width as u64], &poisoned_rht);

        // Pass 2: late misses written into canonical `product` (leaving canonical hits intact).
        for r in [1usize, 3] {
            product_host[r * width..(r + 1) * width]
                .copy_from_slice(&miss_vals[r * width..(r + 1) * width]);
        }
        let product_p2 = tensor(&device, DType::BF16, &[rows as u64, width as u64], &product_host);
        kernel
            .call(
                &charges,
                block_fwht_256::Args {
                    input: &product_p2,
                    seed: GOLDEN_SEED,
                    layer,
                    role: rht::ROLE_DOWN,
                    block_offset: 0,
                    result: &mut product_rht_p2,
                },
            )
            .unwrap();
        let pass2_out = read_floats(DType::BF16, &product_rht_p2);
        // Every row (both retained hits and newly produced misses) matches 1x-rotated output bit-for-bit!
        for r in 0..rows {
            for j in 0..width {
                assert_eq!(
                    pass2_out[r * width + j].to_bits(),
                    expected_rht[r * width + j].to_bits(),
                    "pass 2 row {r} col {j} double-transform or poison leak on {:?}",
                    device.backend()
                );
            }
        }
    }
}

#[test]
fn wht256_role_and_layer_sentinel_match_pure_hadamard_cpu_and_gpu() {
    // Pure WHT256 (D = +1, zero SplitMix64 sign flips) is triggered by either
    // `role == ROLE_WHT256` or `layer == LAYER_WHT256`, and is strictly self-inverse.
    let rows = 3usize;
    let width = 512usize;
    let x = pattern(rows * width, 9001);

    // Pure Sylvester H_256 / 16 reference without any sign flips.
    let pure_wht = |input: &[f32]| -> Vec<f32> {
        let mut out = input.to_vec();
        for r in 0..rows {
            for b in 0..(width / 256) {
                let slice = &mut out[r * width + b * 256..r * width + (b + 1) * 256];
                let mut h = 1usize;
                while h < 256 {
                    let mut i = 0usize;
                    while i < 256 {
                        for j in 0..h {
                            let u = slice[i + j];
                            let v = slice[i + j + h];
                            slice[i + j] = u + v;
                            slice[i + j + h] = u - v;
                        }
                        i += h * 2;
                    }
                    h <<= 1;
                }
                for v in slice.iter_mut() {
                    *v *= 1.0 / 16.0;
                }
            }
        }
        out
    };

    let expected_f32 = pure_wht(&x);
    let roundtrip = pure_wht(&expected_f32);
    for (i, (&orig, &rt)) in x.iter().zip(&roundtrip).enumerate() {
        assert!((orig - rt).abs() < 1e-6, "WHT256 self-inverse mismatch at {i}: {orig} vs {rt}");
    }

    for device in seismic_native_tests::every_device() {
        for (label, layer, role) in [
            ("ROLE_WHT256", 7u32, rht::ROLE_WHT256),
            ("LAYER_WHT256", rht::LAYER_WHT256, rht::ROLE_DOWN),
        ] {
            let actual = run_fwht(&device, DType::F32, rows, width, &x, GOLDEN_SEED, layer, role, 0);
            for (i, (&got, &want)) in actual.iter().zip(&expected_f32).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "WHT256 {label} F32 bit mismatch at {i} on {:?}: got {got}, want {want}",
                    device.backend()
                );
            }
        }
    }
}

#[test]
fn routed_experts_gated_wht256_and_rht256_parity_cpu_and_gpu() {
    // End-to-end SwiGLU gated MoE (`routed_experts`) parity under both RHT256
    // (`rht_layer = 3`) and WHT256 (`rht_layer = LAYER_WHT256`):
    //   gate_up(X @ Q, W_gate @ Q, W_up @ Q) == gate_up(X, W_gate, W_up)
    //   down(act @ Q_down, W_down @ Q_down)  == down(act, W_down)
    let m = 4usize;
    let h = 256usize;
    let f = 256usize;
    let e = 4usize;
    let k = 2usize;
    let tile = 32usize;
    let blocks = e + (m * k).div_ceil(tile);

    let x = pattern(m * h, 9201);
    let w_gate: Vec<f32> = pattern(e * f * h, 9202).into_iter().map(|v| v * 0.08).collect();
    let w_up: Vec<f32> = pattern(e * f * h, 9203).into_iter().map(|v| v * 0.08).collect();
    let w_down: Vec<f32> = pattern(e * h * f, 9204).into_iter().map(|v| v * 0.08).collect();
    let routes: Vec<i32> = vec![0, 2, 1, 3, 2, 0, 3, 1];

    for device in seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(&device);
        let bf16 = seismic::Element::bf16();

        let group_entry = routed_group::native_entry();
        let group_spec = if device.backend() == seismic::BackendName::Cpu {
            seismic::NativeSpecialization::new()
        } else {
            let mut s = seismic::NativeSpecialization::new()
                .with_static("E", e as u64)
                .with_static("K", k as u64);
            if device.backend() == seismic::BackendName::Metal {
                s = s.with_static("T", tile as u64);
            }
            s
        };
        let group_kernel = declared::prepared(&device, &group_entry, &group_spec).unwrap();
        let first = i32_tensor(&device, &[1], &[0]);
        let rows_t = i32_tensor(&device, &[1], &[m as i32]);
        let routes_t = i32_tensor(&device, &[m as u64, k as u64], &routes);
        let mut counts = i32_tensor(&device, &[e as u64], &vec![0; e]);
        let mut order = i32_tensor(&device, &[blocks as u64, tile as u64], &vec![-1; blocks * tile]);
        let mut inverse = i32_tensor(&device, &[m as u64, k as u64], &vec![0; m * k]);
        let mut block_experts = i32_tensor(&device, &[blocks as u64], &vec![0; blocks]);
        let mut used = i32_tensor(&device, &[1], &[0]);
        group_kernel
            .call(
                &charges,
                routed_group::Args {
                    first: &first,
                    rows: &rows_t,
                    routes: &routes_t,
                    counts: &mut counts,
                    order: &mut order,
                    inverse: &mut inverse,
                    blocks: &mut block_experts,
                    used: &mut used,
                },
            )
            .unwrap();

        let map = i32_tensor(&device, &[0, constants::MAP_WORDS], &[]);
        let step = i32_tensor(&device, &[0], &[]);
        let no_scale = tensor(&device, DType::F32, &[0, 0], &[]);
        let no_limit = i32_tensor(&device, &[0, 0], &[]);
        let chunk_div = i32_tensor(&device, &[0, 1], &[]);

        let run_case = |norm_vals: &[f32],
                        gate_vals: &[f32],
                        up_vals: &[f32],
                        down_vals: &[f32],
                        rht_on: bool,
                        rht_seed: u64,
                        rht_layer: u32| {
            let entry = routed_experts::native_entry_with(routed_experts::Elements {
                A: bf16,
                EGW: bf16,
                EUW: bf16,
                EDW: bf16,
            });
            let spec = if device.backend() == seismic::BackendName::Cpu {
                seismic::NativeSpecialization::new()
            } else {
                let mut s = seismic::NativeSpecialization::new()
                    .with_static("H", h as u64)
                    .with_static("F", f as u64)
                    .with_static("GS", 0)
                    .with_static("GR", 0)
                    .with_static("US", 0)
                    .with_static("UR", 0)
                    .with_static("DS", 0)
                    .with_static("DR", 0)
                    .with_static("LB", 0)
                    .with_static("RHT", u64::from(rht_on));
                if device.backend() == seismic::BackendName::Metal {
                    s = s.with_static("T", tile as u64);
                }
                if device.backend() == seismic::BackendName::Cuda {
                    s = s.with_static("CD", 1);
                }
                s
            };
            let kernel = declared::prepared(&device, &entry, &spec).unwrap();
            let norm_t = tensor(&device, DType::BF16, &[m as u64, h as u64], norm_vals);
            let gate_t = tensor(&device, DType::BF16, &[e as u64, f as u64, h as u64], gate_vals);
            let up_t = tensor(&device, DType::BF16, &[e as u64, f as u64, h as u64], up_vals);
            let down_t = tensor(&device, DType::BF16, &[e as u64, h as u64, f as u64], down_vals);
            let rht_t = i32_tensor(&device, &[0, u64::from(rht_on)], &[]);
            let out = kernel
                .call(
                    &charges,
                    routed_experts::Args {
                        first: &first,
                        rows: &rows_t,
                        normalized: &norm_t,
                        order: &order,
                        blocks: &block_experts,
                        used: &used,
                        expert_gate: &gate_t,
                        expert_up: &up_t,
                        expert_down: &down_t,
                        map: &map,
                        step: &step,
                        records_gate: &gate_t,
                        records_up: &up_t,
                        records_down: &down_t,
                        gate_scale: &no_scale,
                        up_scale: &no_scale,
                        down_scale: &no_scale,
                        activation: 0, // SiLU (SwiGLU)
                        glu_limit: &no_limit,
                        chunk_div: &chunk_div,
                        rht: &rht_t,
                        rht_seed,
                        rht_layer,
                    },
                )
                .unwrap()
                .value;
            read_floats(DType::BF16, &out)
        };

        let canon = run_case(&x, &w_gate, &w_up, &w_down, false, 0, 0);
        let used_blocks = i32::from_le_bytes(used.read_to_host().unwrap()[..4].try_into().unwrap()) as usize;
        let order_host: Vec<i32> = order
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();

        for (label, seed, layer, up_role, down_role) in [
            ("RHT256", GOLDEN_SEED, 3u32, rht::ROLE_UP, rht::ROLE_DOWN),
            ("RHT256_FIXED", rht::RHT256_FIXED_SEED, 3u32, rht::ROLE_UP, rht::ROLE_DOWN),
            ("WHT256", 0u64, rht::LAYER_WHT256, rht::ROLE_WHT256, rht::ROLE_WHT256),
        ] {
            let x_rot = run_fwht(&device, DType::BF16, m, h, &x, seed, layer, up_role, 0);
            let w_gate_rot = cpu_ref_fwht(DType::BF16, e * f, h, &w_gate, seed, layer, up_role, 0);
            let w_up_rot = cpu_ref_fwht(DType::BF16, e * f, h, &w_up, seed, layer, up_role, 0);
            let w_down_rot = cpu_ref_fwht(DType::BF16, e * h, f, &w_down, seed, layer, down_role, 0);
            let rotated = run_case(&x_rot, &w_gate_rot, &w_up_rot, &w_down_rot, true, seed, layer);

            let mut sq_err = 0.0f64;
            let mut sq_ref = 0.0f64;
            for b in 0..used_blocks {
                for t in 0..tile {
                    if order_host[b * tile + t] >= 0 {
                        let base = (b * tile + t) * h;
                        for c in 0..h {
                            let a = f64::from(rotated[base + c]);
                            let r = f64::from(canon[base + c]);
                            sq_err += (a - r).powi(2);
                            sq_ref += r.powi(2);
                        }
                    }
                }
            }
            let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
            assert!(
                rel_l2 < 2.5e-2,
                "routed_experts gated {label} parity failed on {:?}: rel_l2={rel_l2}",
                device.backend()
            );
        }
    }
}

/// Bit-for-bit parity and orthogonality for the universal fixed 256-bit `RHT256`
/// sign mask (`seed = 0x52485432`, `RHT256_NEG_MASK`) across all backends, plus
/// invariance across layer/role/block_offset and preservation of `WHT256` (`D = +1`).
#[test]
fn universal_fixed_rht256_bit_for_bit_and_orthogonality_all_backends() {
    // Exhaustively verify all 256 bits against canonical ggml RHT256_NEG_MASK.
    assert_eq!(rht::RHT256_FIXED_SEED, magnitude_ggml::RHT256_FIXED_SEED);
    assert_eq!(rht::RHT256_NEG_MASK, magnitude_ggml::RHT256_NEG_MASK);
    for lane in 0u8..=255 {
        let word = magnitude_ggml::RHT256_NEG_MASK[(lane >> 5) as usize];
        let expected = ((word >> (lane & 31)) & 1) != 0;
        assert_eq!(rht::fixed_lane_negated(lane), expected, "lane {lane}");
        assert_eq!(
            rht::sign(rht::RHT256_FIXED_SEED, 7, rht::ROLE_UP, 13, lane),
            if expected { -1.0 } else { 1.0 },
            "sign by fixed seed lane {lane}"
        );
        assert_eq!(
            rht::sign(0, 0, rht::ROLE_RHT256_FIXED, 0, lane),
            if expected { -1.0 } else { 1.0 },
            "sign by fixed role lane {lane}"
        );
        assert_eq!(
            rht::sign(0, rht::LAYER_RHT256_FIXED, 0, 0, lane),
            if expected { -1.0 } else { 1.0 },
            "sign by fixed layer lane {lane}"
        );
        // WHT256 (D = +1) remains untouched.
        assert_eq!(rht::sign(0, rht::LAYER_WHT256, rht::ROLE_WHT256, 0, lane), 1.0);
    }

    let rows = 3usize;
    let width = 512usize;
    let x: Vec<f32> = (0..rows * width)
        .map(|i| (((i * 37 + 11) % 199) as f32 - 99.0) * 0.03125)
        .collect();
    let w: Vec<f32> = (0..rows * width)
        .map(|i| (((i * 53 + 17) % 197) as f32 - 98.0) * 0.03125)
        .collect();

    for device in seismic_native_tests::every_device() {
        // 1. Bit-for-bit parity vs CPU reference across F32, BF16, F16.
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let expected = cpu_ref_fwht(dtype, rows, width, &x, rht::RHT256_FIXED_SEED, 0, rht::ROLE_UP, 0);
            for &(label, seed, layer, role, block_offset) in &[
                ("seed", rht::RHT256_FIXED_SEED, 0u32, rht::ROLE_UP, 0u32),
                ("seed_other_layer_role_offset", rht::RHT256_FIXED_SEED, 41u32, rht::ROLE_DOWN, 19u32),
                ("role_flag", 0u64, 5u32, rht::ROLE_RHT256_FIXED, 7u32),
                ("layer_flag", 0u64, rht::LAYER_RHT256_FIXED, rht::ROLE_UP, 3u32),
            ] {
                let actual = run_fwht(&device, dtype, rows, width, &x, seed, layer, role, block_offset);
                assert_eq!(
                    actual.len(),
                    expected.len(),
                    "{:?} {dtype:?} {label} length mismatch",
                    device.backend()
                );
                for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{:?} {dtype:?} {label} mismatch at {i}: got {a} ({:#010x}) vs {b} ({:#010x})",
                        device.backend(),
                        a.to_bits(),
                        b.to_bits()
                    );
                }
            }
        }

        // 2. Exact orthogonality: dot(RHT256(x), RHT256(w)) == dot(x, w) per row.
        let x_rot = run_fwht(&device, DType::F32, rows, width, &x, rht::RHT256_FIXED_SEED, 0, rht::ROLE_UP, 0);
        let w_rot = run_fwht(&device, DType::F32, rows, width, &w, rht::RHT256_FIXED_SEED, 0, rht::ROLE_UP, 0);
        for r in 0..rows {
            let dot_orig: f64 = x[r * width..(r + 1) * width]
                .iter()
                .zip(&w[r * width..(r + 1) * width])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let dot_rot: f64 = x_rot[r * width..(r + 1) * width]
                .iter()
                .zip(&w_rot[r * width..(r + 1) * width])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let rel = (dot_rot - dot_orig).abs() / dot_orig.abs().max(1e-6);
            assert!(
                rel < 1e-5,
                "{:?} fixed RHT256 orthogonality failed row {r}: orig={dot_orig} rot={dot_rot} rel={rel}",
                device.backend()
            );
        }

        // 3. WHT256 (D = +1) stays bit-identical to its reference and distinct from fixed RHT256.
        let wht_got = run_fwht(&device, DType::F32, rows, width, &x, 0, rht::LAYER_WHT256, rht::ROLE_WHT256, 0);
        let wht_ref = cpu_ref_fwht(DType::F32, rows, width, &x, 0, rht::LAYER_WHT256, rht::ROLE_WHT256, 0);
        assert_eq!(wht_got, wht_ref, "{:?} WHT256 mismatch", device.backend());
        assert_ne!(wht_got, x_rot, "{:?} fixed RHT256 must differ from WHT256", device.backend());
    }
}
