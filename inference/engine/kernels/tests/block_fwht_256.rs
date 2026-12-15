//! Exact bit-for-bit golden vector tests, BF16/F16 rotation-only parity tests,
//! grouped prefill (`routed_experts_up` RHT=1) parity tests, and split
//! early-hit / late-miss poisoned-hit zero-double-transform tests for
//! `block_fwht_256` (`rht256`) across CPU and GPU backends.

use magnitude_kernels::entries::{block_fwht_256, routed_experts_up};
use seismic::kernel::CertifiedTensor;
use seismic::PrecisionContract;
use seismic_lang::rht::{self, Role};
use seismic_lang::{registry, types::DType};

const GOLDEN_SEED: u64 = 0x517C_C1B7_2722_0A95;

#[path = "common/grouped.rs"]
mod grouped;
#[path = "common/tensors.rs"]
mod tensors;
use tensors::{element, i32_tensor, read_floats, tensor};

fn run_fwht(
    device: &seismic::Device,
    dtype: DType,
    rows: usize,
    width: usize,
    input: &[f32],
    seed: u64,
    layer: u32,
    role: Role,
    block_offset: u32,
) -> Vec<f32> {
    let kernel = device
        .prepare_kernel::<block_fwht_256::Entry>(&block_fwht_256::Spec {
            a: element(dtype),
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let in_t = tensor(device, dtype, &[rows as u64, width as u64], input);
    let mut out_t = tensor(
        device,
        dtype,
        &[rows as u64, width as u64],
        &vec![0.0; rows * width],
    );
    kernel
        .dispatch_in_place(&block_fwht_256::Args {
            input: &in_t,
            seed,
            layer,
            role: role as u32,
            block_offset,
            result: &mut out_t,
        })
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
    role: Role,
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
        rht::transform_row_f32(
            &mut out[r * width..(r + 1) * width],
            seed,
            layer,
            role,
            block_offset,
        );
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

// Independent deterministic stimulus generator, unchanged from the golden fixture.
fn splitmix64(x: u64) -> u64 {
    let x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn pattern(count: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..count)
        .map(|_| {
            s = splitmix64(s);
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
    let sign_samples: [(u32, Role, u32, u8, f32); 6] = [
        (0, Role::Up, 0, 0, -1.0),
        (0, Role::Up, 0, 1, -1.0),
        (0, Role::Up, 0, 255, -1.0),
        (0, Role::Down, 0, 0, -1.0),
        (13, Role::Up, 7, 42, 1.0),
        (31, Role::Down, 15, 199, 1.0),
    ];
    for (layer, role, block_idx, lane, expected) in sign_samples {
        let mut impulse = [0.0; rht::BLOCK_SIZE];
        impulse[usize::from(lane)] = 16.0;
        rht::transform_block_f32(&mut impulse, GOLDEN_SEED, layer, role, block_idx);
        assert_eq!(
            impulse[0], expected,
            "sign mismatch at layer={layer} role={role:?} block={block_idx} lane={lane}"
        );
    }

    // 2. Exact impulse responses from golden_fwht_vectors.json (checked bit-for-bit on every device).
    let impulses: [(usize, f32, u32, Role, u32, [f32; 16], [f32; 16]); 3] = [
        (0, 1.0, 0, Role::Up, 0, [-0.0625; 16], [-0.0625; 16]),
        (
            17,
            -3.5,
            2,
            Role::Down,
            3,
            [
                -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875,
                0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875,
            ],
            [
                0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875,
                -0.21875, 0.21875, -0.21875, 0.21875, -0.21875, 0.21875, -0.21875,
            ],
        ),
        (
            255,
            8.0,
            5,
            Role::Up,
            11,
            [
                0.5, -0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, 0.5, -0.5, -0.5, 0.5,
            ],
            [
                0.5, -0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, 0.5, -0.5, -0.5, 0.5,
            ],
        ),
    ];

    let devices = seismic_native_tests::every_device();
    assert!(!devices.is_empty(), "expected at least one Seismic device");

    for device in &devices {
        for (lane, amp, layer, role, block_offset, exp_first, exp_last) in &impulses {
            let mut x = vec![0.0f32; 256];
            x[*lane] = *amp;
            let y = run_fwht(
                device,
                DType::F32,
                1,
                256,
                &x,
                GOLDEN_SEED,
                *layer,
                *role,
                *block_offset,
            );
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
                assert_eq!(
                    y[i].to_bits(),
                    exp_first[i].to_bits(),
                    "first_16 mismatch at i={i}"
                );
                assert_eq!(
                    y[240 + i].to_bits(),
                    exp_last[i].to_bits(),
                    "last_16 mismatch at i={i}"
                );
            }
        }

        // 3. Block-offset consistency: multi-block slice == single-block with block_offset.
        let x_multi = pattern(2 * 1024, 12345);
        let y_multi = run_fwht(device, DType::F32, 2, 1024, &x_multi, GOLDEN_SEED, 4, Role::Up, 0);
        let y_multi_ref = cpu_ref_fwht(DType::F32, 2, 1024, &x_multi, GOLDEN_SEED, 4, Role::Up, 0);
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
            let y_single = run_fwht(device, DType::F32, 2, 256, &slice, GOLDEN_SEED, 4, Role::Up, blk);
            for r in 0..2 {
                for j in 0..256 {
                    let a = y_multi[r * 1024 + (blk as usize) * 256 + j];
                    let b = y_single[r * 256 + j];
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "block_offset={blk} mismatch at ({r}, {j})"
                    );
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
        let x_rot = run_fwht(device, DType::F32, 4, 1024, &x_het, GOLDEN_SEED, 7, Role::Down, 0);
        let w_rot = run_fwht(device, DType::F32, 6, 1024, &w_het, GOLDEN_SEED, 7, Role::Down, 0);
        let ref_out = matmul_nt(&x_het, &w_het, 4, 6, 1024);
        let rot_out = matmul_nt(&x_rot, &w_rot, 4, 6, 1024);
        let num: f64 = rot_out
            .iter()
            .zip(&ref_out)
            .map(|(&a, &b)| f64::from(a - b).powi(2))
            .sum();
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

            for (dtype, max_rel_l2) in [(DType::F32, 1e-5), (DType::F16, 2e-3), (DType::BF16, 1.5e-2)] {
                let xr = run_fwht(device, dtype, m, k, &x, GOLDEN_SEED, 1, Role::Up, 0);
                let wr = run_fwht(device, dtype, n, k, &w, GOLDEN_SEED, 1, Role::Up, 0);
                let xr_ref = cpu_ref_fwht(dtype, m, k, &x, GOLDEN_SEED, 1, Role::Up, 0);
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
    let w_up_rot = cpu_ref_fwht(DType::BF16, e * f, h, &w_up, GOLDEN_SEED, layer, Role::Up, 0);
    let w_down_rot = cpu_ref_fwht(DType::BF16, e * h, f, &w_down, GOLDEN_SEED, layer, Role::Down, 0);

    for device in seismic_native_tests::every_device() {
        let bf16 = seismic::Element::bf16();
        let tables = grouped::run(&device, &routes, k, e, tile, blocks, 0..m).unwrap();
        let order_host = &tables.order;
        let order = i32_tensor(&device, &[blocks as u64, tile as u64], order_host);
        let block_experts = tensors::u32_tensor(&device, &[blocks as u64], &tables.blocks);
        let used = tensors::u32_tensor(&device, &[1], &[tables.used]);
        let tier_slots: Vec<_> = (0..e as i32).map(|slot| -2 - slot).collect();
        let placement = i32_tensor(&device, &[e as u64], &tier_slots);
        let run_case = |norm_vals: &[f32], up_vals: &[f32], down_vals: &[f32], rht_on: bool| {
            let kernel = device
                .prepare_kernel::<routed_experts_up::Entry>(&routed_experts_up::Spec {
                    act: routed_experts_up::UpActivation::Relu2,
                    use_rht: rht_on,
                    a: bf16,
                    euw: bf16,
                    edw: bf16,
                    has_records_up: false,
                    has_records_down: false,
                    has_up_scale: false,
                    precision: PrecisionContract::Exact,
                })
                .unwrap();
            let norm_t = tensor(&device, DType::BF16, &[m as u64, h as u64], norm_vals);
            let up_t = tensor(&device, DType::BF16, &[e as u64, f as u64, h as u64], up_vals);
            let down_t = tensor(&device, DType::BF16, &[e as u64, h as u64, f as u64], down_vals);
            let mut out = tensor(
                &device,
                DType::BF16,
                &[blocks as u64, tile as u64, h as u64],
                &vec![f32::NAN; blocks * tile * h],
            );
            kernel
                .dispatch_with_dims(
                    &routed_experts_up::Args {
                        normalized: &norm_t,
                        order: CertifiedTensor::host(&order),
                        blocks: CertifiedTensor::host(&block_experts),
                        used: &used,
                        placement: CertifiedTensor::host(&placement),
                        expert_up: &up_t,
                        expert_down: &down_t,
                        records_up: None,
                        records_down: None,
                        up_scale: None,
                        rht_seed: if rht_on { GOLDEN_SEED } else { 0 },
                        rht_layer: if rht_on { layer } else { 0 },
                        out: &mut out,
                    },
                    &routed_experts_up::OutputArgs::default(),
                    &[("R", 1)],
                )
                .unwrap();
            read_floats(DType::BF16, &out)
        };

        let x_rot = run_fwht(&device, DType::BF16, m, h, &x, GOLDEN_SEED, layer, Role::Up, 0);
        let canon = run_case(&x, &w_up, &w_down, false);
        let rotated = run_case(&x_rot, &w_up_rot, &w_down_rot, true);

        let used_blocks = tables.used as usize;
        assert_eq!(order_host.iter().filter(|&&i| i >= 0).count(), m * k);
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
        assert!(
            sq_ref > 0.0,
            "grouped reference must contain active expert output"
        );
        let rel_l2 = (sq_err / sq_ref).sqrt();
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
    // -> `B * T = 65600 > 65535`), launching `routed_experts_up` with `USE_RHT = true`
    // must keep every hardware grid dimension within `maxGridSize.y` /
    // `maxComputeWorkGroupCount.y == 65535` on CUDA and Vulkan and preserve exact
    // `block * T + tile_row` indexing past 65535.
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
    let w_up_rot = cpu_ref_fwht(DType::BF16, e * f, h, &w_up, GOLDEN_SEED, layer, Role::Up, 0);
    let w_down_rot = cpu_ref_fwht(DType::BF16, e * h, f, &w_down, GOLDEN_SEED, layer, Role::Down, 0);

    for device in seismic_native_tests::every_device() {
        let bf16 = seismic::Element::bf16();
        let is_cpu = device.backend() == seismic::BackendName::Cpu;
        let used_blocks = if is_cpu { 4usize } else { blocks };

        let mut order_host = vec![-1i32; blocks * tile];
        let mut block_experts_host = vec![0u32; blocks];
        let blocks_per_expert = blocks.div_ceil(e);
        for b in 0..used_blocks {
            block_experts_host[b] = (b / blocks_per_expert) as u32;
            for t in 0..tile {
                order_host[b * tile + t] = ((b + t) % m) as i32;
            }
        }

        let order = i32_tensor(&device, &[blocks as u64, tile as u64], &order_host);
        let block_experts = tensors::u32_tensor(&device, &[blocks as u64], &block_experts_host);
        let used = tensors::u32_tensor(&device, &[1], &[used_blocks as u32]);
        let tier_slots: Vec<i32> = (0..e as i32).map(|slot| -2 - slot).collect();
        let placement = i32_tensor(&device, &[e as u64], &tier_slots);

        let run_case = |norm_vals: &[f32], up_vals: &[f32], down_vals: &[f32], rht_on: bool| {
            let kernel = device
                .prepare_kernel::<routed_experts_up::Entry>(&routed_experts_up::Spec {
                    act: routed_experts_up::UpActivation::Relu2,
                    use_rht: rht_on,
                    a: bf16,
                    euw: bf16,
                    edw: bf16,
                    has_records_up: false,
                    has_records_down: false,
                    has_up_scale: false,
                    precision: PrecisionContract::Exact,
                })
                .unwrap();
            let norm_t = tensor(&device, DType::BF16, &[m as u64, h as u64], norm_vals);
            let up_t = tensor(&device, DType::BF16, &[e as u64, f as u64, h as u64], up_vals);
            let down_t = tensor(&device, DType::BF16, &[e as u64, h as u64, f as u64], down_vals);
            let mut out = tensor(
                &device,
                DType::BF16,
                &[blocks as u64, tile as u64, h as u64],
                &vec![f32::NAN; blocks * tile * h],
            );
            kernel
                .dispatch_with_dims(
                    &routed_experts_up::Args {
                        normalized: &norm_t,
                        order: CertifiedTensor::host(&order),
                        blocks: CertifiedTensor::host(&block_experts),
                        used: &used,
                        placement: CertifiedTensor::host(&placement),
                        expert_up: &up_t,
                        expert_down: &down_t,
                        records_up: None,
                        records_down: None,
                        up_scale: None,
                        rht_seed: if rht_on { GOLDEN_SEED } else { 0 },
                        rht_layer: if rht_on { layer } else { 0 },
                        out: &mut out,
                    },
                    &routed_experts_up::OutputArgs::default(),
                    &[("R", 1)],
                )
                .unwrap();
            read_floats(DType::BF16, &out)
        };

        let x_rot = run_fwht(&device, DType::BF16, m, h, &x, GOLDEN_SEED, layer, Role::Up, 0);
        let canon = run_case(&x, &w_up, &w_down, false);
        let rotated = run_case(&x_rot, &w_up_rot, &w_down_rot, true);

        let check_blocks: &[usize] = if is_cpu {
            &[0, 1, 2, 3]
        } else {
            // Covers start, midpoint, and tail past 65535 (`2049 * 32 + 31 = 65599`).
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
                        "non-finite output at block={b} tile_row={t} col={c} on {:?}",
                        device.backend()
                    );
                    sq_err += (a - r).powi(2);
                    sq_ref += r.powi(2);
                }
            }
        }
        assert!(
            sq_ref > 0.0,
            "grouped reference must contain active expert output"
        );
        let rel_l2 = (sq_err / sq_ref).sqrt();
        assert!(
            rel_l2 < 2.5e-2,
            "routed_experts_up RHT=1 large grid (B={blocks}, T={tile}) parity failed on {:?}: rel_l2={rel_l2}",
            device.backend()
        );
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
        expected_canonical[r * width..(r + 1) * width].copy_from_slice(&hit_vals[r * width..(r + 1) * width]);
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
        Role::Down,
        0,
    );

    for device in seismic_native_tests::every_device() {
        let kernel = device
            .prepare_kernel::<block_fwht_256::Entry>(&block_fwht_256::Spec {
                a: element(DType::BF16),
                precision: PrecisionContract::Exact,
            })
            .unwrap();

        // Pass 1: early hits written to canonical `product`; miss slots still uninitialized/poisoned.
        let mut product_host = vec![999.0f32; rows * width];
        for r in [0usize, 2] {
            product_host[r * width..(r + 1) * width].copy_from_slice(&hit_vals[r * width..(r + 1) * width]);
        }
        let product_p1 = tensor(&device, DType::BF16, &[rows as u64, width as u64], &product_host);
        let mut product_rht = tensor(
            &device,
            DType::BF16,
            &[rows as u64, width as u64],
            &vec![0.0; rows * width],
        );
        kernel
            .dispatch_in_place(&block_fwht_256::Args {
                input: &product_p1,
                seed: GOLDEN_SEED,
                layer,
                role: Role::Down as u32,
                block_offset: 0,
                result: &mut product_rht,
            })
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
        let mut product_rht_p2 = tensor(&device, DType::BF16, &[rows as u64, width as u64], &poisoned_rht);

        // Pass 2: late misses written into canonical `product` (leaving canonical hits intact).
        for r in [1usize, 3] {
            product_host[r * width..(r + 1) * width].copy_from_slice(&miss_vals[r * width..(r + 1) * width]);
        }
        let product_p2 = tensor(&device, DType::BF16, &[rows as u64, width as u64], &product_host);
        kernel
            .dispatch_in_place(&block_fwht_256::Args {
                input: &product_p2,
                seed: GOLDEN_SEED,
                layer,
                role: Role::Down as u32,
                block_offset: 0,
                result: &mut product_rht_p2,
            })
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
