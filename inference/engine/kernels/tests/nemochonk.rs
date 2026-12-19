//! Mistral 5 ("NemoChonk") kernel contract parity across Metal, CUDA, Vulkan
//! and CPU:
//! - `stream_read_static` (static wide residual read + join)
//! - `delta_product_project`, `delta_product_step`, `delta_product_chunk`
//!   (square & rectangular `DV != DK`, `P = 3`, `decay_min`, `GateBeforeNorm`,
//!   speculative tape save/rewind, and wide `DK=128, DV=128/192` stress shapes)
//! - `routed_select` `score = 3` (`sigmoid` weights, `logit + bias` ranking)
//! - `dense_up` clamped ReLU² (`clamped_relu2_code`)
//! - `vision_attention` negative `log_base` (Pixtral interleaved 2D RoPE)

mod common;
mod declared;

use magnitude_kernels::{
    clamped_relu2_code, delta_product_chunk, delta_product_project, delta_product_step, dense_up,
    routed_select, stream_read_static, vision_attention,
};
#[cfg(target_os = "macos")]
use magnitude_kernels::{delta_product_project_convolved, delta_product_step_convolved};
use seismic::{
    BackendName, Device, Element, NativeSpecialization, SlabFill, SlabRegion, Tensor,
};
use seismic_lang::{
    entry::ElementBindings,
    failure::SourceTermination,
    interp::{Arg, Interpreter, OutcomeValue, TensorData},
    reference_math::ReferenceScalar,
    registry,
    types::DType,
};

fn devices() -> Vec<Device> {
    use BackendName::{Cpu, Cuda, Metal, Vulkan};
    let accelerator = if cfg!(target_os = "macos") { Metal } else { Cuda };
    seismic_native_tests::first_and_cpu(&[accelerator], &[Metal, Cuda, Vulkan, Cpu])
}

fn is_cpu(device: &Device) -> bool {
    device.backend() == BackendName::Cpu
}

fn spec_on(device: &Device, statics: &[(&str, u64)]) -> NativeSpecialization {
    if is_cpu(device) {
        return NativeSpecialization::new();
    }
    statics.iter().fold(
        NativeSpecialization::new(),
        |s, (name, val)| s.with_static(*name, *val),
    )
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

fn make_tensor(device: &Device, element: Element, shape: &[u64], bytes: &[u8]) -> Tensor {
    let mut t = Tensor::shared(&seismic::Charges::tally(device), element, shape).unwrap();
    if !bytes.is_empty() {
        t.write_from_host(bytes).unwrap();
    }
    t
}

fn f32_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    make_tensor(device, Element::f32(), shape, &bytes)
}

fn i32_tensor(device: &Device, shape: &[u64], values: &[i32]) -> Tensor {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    make_tensor(device, Element::i32(), shape, &bytes)
}

fn bf16_round(v: f32) -> f32 {
    registry::bf16_round(v)
}

fn bf16_bits(v: f32) -> u16 {
    (bf16_round(v).to_bits() >> 16) as u16
}

fn bf16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| bf16_bits(*v).to_le_bytes())
        .collect();
    make_tensor(device, Element::bf16(), shape, &bytes)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits >> 15 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let man = f32::from(bits & 0x3ff);
    sign * if exp == 0 {
        man * 2f32.powi(-24)
    } else {
        (1.0 + man / 1024.0) * 2f32.powi(exp - 15)
    }
}

fn f16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| registry::f16_bits(*v).to_le_bytes())
        .collect();
    make_tensor(device, Element::f16(), shape, &bytes)
}

fn read_f32(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn read_i32(tensor: &Tensor) -> Vec<i32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn read_bf16(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16))
        .collect()
}

fn read_f16(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(2)
        .map(|b| f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())))
        .collect()
}

enum OracleArg {
    F32Tensor(Vec<usize>, Vec<f32>),
    Bf16Tensor(Vec<usize>, Vec<f32>),
    F16Tensor(Vec<usize>, Vec<f32>),
    I32Tensor(Vec<usize>, Vec<i32>),
    F32(f32),
    I32(i32),
    U32(u32),
    Bool(bool),
}

fn interpret_full(
    name: &str,
    bindings: &[(&str, DType)],
    args: Vec<OracleArg>,
) -> (Vec<Vec<f32>>, Vec<(usize, Vec<f32>)>) {
    let module = common::kernels();
    let elements = bindings.iter().fold(ElementBindings::new(), |e, (k, d)| {
        e.bind(k, registry::dense(*d))
    });
    let logical = module.entry(module.entry_named(name).unwrap(), &elements).unwrap();
    let mut interp = Interpreter::new(&logical);
    let mapped: Vec<Arg> = args
        .into_iter()
        .map(|arg| match arg {
            OracleArg::F32Tensor(shape, vals) => Arg::Tensor(interp.add_tensor(
                TensorData::dense(DType::F32, shape, vals.into_iter().map(f64::from).collect()),
            )),
            OracleArg::Bf16Tensor(shape, vals) => Arg::Tensor(interp.add_tensor(
                TensorData::dense(
                    DType::BF16,
                    shape,
                    vals.into_iter().map(|v| f64::from(bf16_round(v))).collect(),
                ),
            )),
            OracleArg::F16Tensor(shape, vals) => Arg::Tensor(interp.add_tensor(
                TensorData::dense(
                    DType::F16,
                    shape,
                    vals.into_iter().map(|v| f64::from(f16_to_f32(registry::f16_bits(v)))).collect(),
                ),
            )),
            OracleArg::I32Tensor(shape, vals) => Arg::Tensor(interp.add_tensor(
                TensorData::dense(DType::I32, shape, vals.into_iter().map(f64::from).collect()),
            )),
            OracleArg::F32(v) => Arg::Scalar(ReferenceScalar::F32(v.to_bits())),
            OracleArg::I32(v) => Arg::Scalar(ReferenceScalar::I32(v)),
            OracleArg::U32(v) => Arg::Scalar(ReferenceScalar::U32(v)),
            OracleArg::Bool(v) => Arg::Scalar(ReferenceScalar::Bool(v)),
        })
        .collect();
    let outcome = interp
        .run(&mapped)
        .unwrap_or_else(|e| panic!("{name} interpreter error: {e}"));
    if let SourceTermination::Failed(f) = outcome.termination() {
        panic!("{name} interpreter failed: {f}");
    }
    let results = outcome
        .results()
        .map(|r| {
            let OutcomeValue::Tensor(t) = r.value() else {
                panic!("expected tensor result from {name}");
            };
            (0..t.element_count()).map(|i| t.read(i).unwrap() as f32).collect()
        })
        .collect();
    let inputs = outcome
        .inputs()
        .map(|inp| {
            let t = inp.tensor();
            (
                inp.ordinal(),
                (0..t.element_count()).map(|i| t.read(i).unwrap() as f32).collect(),
            )
        })
        .collect();
    (results, inputs)
}

fn interpret(name: &str, bindings: &[(&str, DType)], args: Vec<OracleArg>) -> Vec<Vec<f32>> {
    interpret_full(name, bindings, args).0
}

fn assert_close(label: &str, actual: &[f32], expected: &[f32], abs_tol: f32, rel_tol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let mut worst = 0.0f32;
    let mut worst_idx = 0usize;
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "{label}[{i}] non-finite: {a}");
        let err = (a - e).abs();
        let limit = abs_tol + rel_tol * e.abs();
        if err > worst {
            worst = err;
            worst_idx = i;
        }
        assert!(
            err <= limit,
            "{label}[{i}]: actual={a} expected={e} err={err:.3e} > limit={limit:.3e}"
        );
    }
    let _ = (worst, worst_idx);
}

#[test]
fn stream_read_static_matches_portable_oracle() {
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for &(m, h, s, w, d) in &[
            (1usize, 128usize, 4usize, 1usize, 0usize),
            (7, 128, 4, 1, 0),
            (4, 128, 4, 0, 0),
            (1, 128, 4, 1, 1),
            (1, 130, 1, 1, 1),
            (5, 130, 3, 1, 1),
        ] {
            let hidden = pattern(m * s * h, 11 + m as u32 + s as u32, 1.5);
            let read = pattern(s, 23, 0.7);
            let read2 = if d == 1 { pattern(s, 29, 0.9) } else { vec![] };
            let write = if w == 1 { pattern(s, 37, 0.8) } else { vec![] };
            let mix = if w == 1 { pattern(s * s, 41, 0.5) } else { vec![] };

            let oracle = interpret(
                "stream_read_static",
                &[],
                vec![
                    OracleArg::F32Tensor(vec![m, s, h], hidden.clone()),
                    OracleArg::F32Tensor(vec![s], read.clone()),
                    OracleArg::F32Tensor(vec![d * s], read2.clone()),
                    OracleArg::F32Tensor(vec![w * s], write.clone()),
                    OracleArg::F32Tensor(vec![w * s, s], mix.clone()),
                ],
            );
            let spec = spec_on(
                &device,
                &[("H", h as u64), ("S", s as u64), ("W", w as u64), ("D", d as u64)],
            );
            let kernel = declared::prepared(
                &device,
                &stream_read_static::native_entry(),
                &spec,
            )
            .unwrap();
            let out = kernel
                .call(
                    &charges,
                    stream_read_static::Args {
                        hidden: &f32_tensor(&device, &[m as u64, s as u64, h as u64], &hidden),
                        read: &f32_tensor(&device, &[s as u64], &read),
                        read2: &f32_tensor(&device, &[(d * s) as u64], &read2),
                        write: &f32_tensor(&device, &[(w * s) as u64], &write),
                        mix: &f32_tensor(&device, &[(w * s) as u64, s as u64], &mix),
                    },
                )
                .unwrap();
            let tag = format!("stream_read_static {:?} M={m} H={h} S={s} W={w} D={d}", device.backend());
            assert_close(&format!("{tag} input"), &read_f32(&out.r0), &oracle[0], 1e-5, 1e-5);
            if w == 1 {
                assert_close(&format!("{tag} join"), &read_f32(&out.r1), &oracle[1], 1e-6, 1e-6);
            }
            if d == 1 {
                assert_close(&format!("{tag} input2"), &read_f32(&out.r2), &oracle[2], 1e-5, 1e-5);
            }
        }
    }
}

#[test]
fn delta_product_project_matches_portable_oracle() {
    const M: usize = 5;
    const H: usize = 128;
    const NK: usize = 2;
    const NV: usize = 4;
    const DK: usize = 32;
    const DV: usize = 64;
    const P: usize = 3;
    let qkv_cols = (1 + P) * NK * DK + P * NV * DV;
    let gate_cols = NV * DV;

    let hidden = pattern(M * H, 101, 1.0);
    let norm = pattern(H, 102, 0.5).into_iter().map(|v| v + 1.0).collect::<Vec<_>>();
    let qkv_w = pattern(qkv_cols * H, 103, 0.2);
    let gate_w = pattern(gate_cols * H, 104, 0.2);
    let alpha_w = pattern(NV * H, 105, 0.2);
    let beta_w = pattern(P * NV * H, 106, 0.2);

    let oracle = interpret(
        "delta_product_project",
        &[
            ("A", DType::BF16),
            ("NW", DType::F32),
            ("QW", DType::BF16),
            ("GW", DType::BF16),
            ("AW", DType::BF16),
            ("BW", DType::BF16),
        ],
        vec![
            OracleArg::F32Tensor(vec![M, H], hidden.clone()),
            OracleArg::F32Tensor(vec![H], norm.clone()),
            OracleArg::Bf16Tensor(vec![qkv_cols, H], qkv_w.clone()),
            OracleArg::Bf16Tensor(vec![gate_cols, H], gate_w.clone()),
            OracleArg::Bf16Tensor(vec![NV, H], alpha_w.clone()),
            OracleArg::Bf16Tensor(vec![P * NV, H], beta_w.clone()),
            OracleArg::I32Tensor(vec![0, NK, DK, P], vec![]),
            OracleArg::F32(1e-5),
            OracleArg::F32Tensor(vec![0], vec![]),
            OracleArg::F32Tensor(vec![0], vec![]),
        ],
    );

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let mut spec = spec_on(
            &device,
            &[
                ("H", H as u64),
                ("PT", 1),
                ("NM", H as u64),
                ("NK", NK as u64),
                ("NV", NV as u64),
                ("DK", DK as u64),
                ("DV", DV as u64),
                ("P", P as u64),
            ],
        );
        if device.backend() == BackendName::Metal {
            spec = spec.with_static("QB", 0).with_static("ZB", 0);
        }
        let kernel = declared::prepared(
            &device,
            &delta_product_project::native_entry_with(delta_product_project::Elements {
                A: Element::bf16(),
                NW: Element::f32(),
                QW: Element::bf16(),
                GW: Element::bf16(),
                AW: Element::bf16(),
                BW: Element::bf16(),
            }),
            &spec,
        )
        .unwrap();
        let form = i32_tensor(&device, &[0, NK as u64, DK as u64, P as u64], &[]);
        let empty = f32_tensor(&device, &[0], &[]);
        let out = kernel
            .call(
                &charges,
                delta_product_project::Args {
                    hidden: &f32_tensor(&device, &[M as u64, H as u64], &hidden),
                    input_norm: &f32_tensor(&device, &[H as u64], &norm),
                    qkv_weight: &bf16_tensor(&device, &[qkv_cols as u64, H as u64], &qkv_w),
                    gate_weight: &bf16_tensor(&device, &[gate_cols as u64, H as u64], &gate_w),
                    alpha_weight: &bf16_tensor(&device, &[NV as u64, H as u64], &alpha_w),
                    beta_weight: &bf16_tensor(&device, &[(P * NV) as u64, H as u64], &beta_w),
                    form: &form,
                    epsilon: 1e-5,
                    qkv_bound: &empty,
                    gate_bound: &empty,
                },
            )
            .unwrap();
        let label = format!("delta_product_project {:?}", device.backend());
        assert_close(&label, &read_bf16(&out.value), &oracle[0], 3e-2, 2e-2);
    }
}

fn run_delta_product_case(
    device: &Device,
    nk: usize,
    nv: usize,
    dk: usize,
    dv: usize,
    p: usize,
    decay_min: f32,
    check_oracle: bool,
) {
    const C: usize = 4;
    const T: usize = 2;
    const S: usize = 4;
    // 2 slots: slot 0 has 1 decode row (with 1 taped step), slot 1 has 9 rows (stop = 7)
    let segments = vec![0i32, 1, 1, 9, 10, 0];
    let m = 10usize;
    let b = 2usize;
    let stop = vec![1i32, 7];
    let prev_bank = vec![1i32, 0];
    let prev_tape = vec![1i32, 0];
    let next_bank = vec![2i32, 3];

    let qkv_ch = (1 + p) * nk * dk + p * nv * dv;
    let proj_w = qkv_ch + nv * dv + (1 + p) * nv;
    let win_rows = C - 1 + T;
    let tape_w = p * nv * dv + p * nk * dk + nv;

    let proj = pattern(m * proj_w, 201 + dv as u32, 0.35);
    let conv = pattern(qkv_ch * C, 202 + dv as u32, 0.25);
    let rate = pattern(nv, 203 + dv as u32, 0.4).into_iter().map(|v| -(v.abs() + 0.3)).collect::<Vec<_>>();
    // Push alpha large enough on head 0 so negative rate * softplus drops below decay_min = -20.0 and clamps.
    let mut time_bias = pattern(nv, 204 + dv as u32, 0.5);
    if decay_min > -1e10 {
        time_bias[0] = 40.0;
    }
    let rec_norm = pattern(nv * dv, 205 + dv as u32, 0.2).into_iter().map(|v| v + 1.0).collect::<Vec<_>>();

    let mut init_win = vec![0.0f32; S * win_rows * qkv_ch];
    let mut init_delta = vec![0.0f32; S * nv * dv * dk];
    let mut init_tape = vec![0.0f32; S * T * tape_w];
    // Populate bank 1 (prev_bank for slot 0) with non-zero state and 1 tape row.
    for (dst, src) in init_win[win_rows * qkv_ch..2 * win_rows * qkv_ch]
        .iter_mut()
        .zip(pattern(win_rows * qkv_ch, 210, 0.2))
    {
        *dst = bf16_round(src);
    }
    for (dst, src) in init_delta[nv * dv * dk..2 * nv * dv * dk]
        .iter_mut()
        .zip(pattern(nv * dv * dk, 211, 0.05))
    {
        *dst = src;
    }
    for (dst, src) in init_tape[T * tape_w..2 * T * tape_w]
        .iter_mut()
        .zip(pattern(T * tape_w, 212, 0.05))
    {
        *dst = src;
    }

    let oracle_out = if check_oracle {
        let (res, mutated) = interpret_full(
            "delta_product_step",
            &[("A", DType::BF16), ("RN", DType::F32)],
            vec![
                OracleArg::Bf16Tensor(vec![m, proj_w], proj.clone()),
                OracleArg::F32Tensor(vec![qkv_ch, C], conv.clone()),
                OracleArg::F32Tensor(vec![nv], rate.clone()),
                OracleArg::F32Tensor(vec![nv], time_bias.clone()),
                OracleArg::F32Tensor(vec![nv * dv], rec_norm.clone()),
                OracleArg::I32Tensor(vec![b + 1, 2], segments.clone()),
                OracleArg::I32Tensor(vec![b], stop.clone()),
                OracleArg::I32Tensor(vec![b], prev_bank.clone()),
                OracleArg::I32Tensor(vec![b], prev_tape.clone()),
                OracleArg::I32Tensor(vec![b], next_bank.clone()),
                OracleArg::Bf16Tensor(vec![S, win_rows, qkv_ch], init_win.clone()),
                OracleArg::F32Tensor(vec![S, nv, dv, dk], init_delta.clone()),
                OracleArg::F32Tensor(vec![S, T, tape_w], init_tape.clone()),
                OracleArg::I32Tensor(vec![0, nk, p], vec![]),
                OracleArg::F32(1e-5),
                OracleArg::F32(1e-6),
                OracleArg::F32(decay_min),
                OracleArg::Bool(false),
                OracleArg::I32(0),
                OracleArg::U32(S as u32),
            ],
        );
        // ordinal 11 is `delta: &slab mut`
        let delta_ref = mutated
            .into_iter()
            .find(|(ord, _)| *ord == 11)
            .expect("delta mutated input")
            .1;
        Some((res[0].clone(), delta_ref))
    } else {
        None
    };

    let run_entry = |chunk: bool| -> (Vec<f32>, Vec<f32>) {
        let charges = seismic::Charges::tally(device);
        let win_region = SlabRegion {
            element: Element::bf16(),
            row_shape: vec![win_rows as u64, qkv_ch as u64],
        };
        let delta_region = SlabRegion {
            element: Element::f32(),
            row_shape: vec![nv as u64, dv as u64, dk as u64],
        };
        let tape_region = SlabRegion {
            element: Element::f32(),
            row_shape: vec![T as u64, tape_w as u64],
        };
        let slabs = common::slab_tensor(device, S as u64, S as u64, &[win_region, delta_region, tape_region]);
        assert_eq!(slabs.add_slab(SlabFill::Zeroed).unwrap(), 0);

        let win_bytes: Vec<u8> = init_win.iter().flat_map(|v| bf16_bits(*v).to_le_bytes()).collect();
        let delta_bytes: Vec<u8> = init_delta.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tape_bytes: Vec<u8> = init_tape.iter().flat_map(|v| v.to_le_bytes()).collect();
        slabs.region_rows(0, 0, S as u64).unwrap().write_from_host(&win_bytes).unwrap();
        slabs.region_rows(1, 0, S as u64).unwrap().write_from_host(&delta_bytes).unwrap();
        slabs.region_rows(2, 0, S as u64).unwrap().write_from_host(&tape_bytes).unwrap();
        let mut window = slabs.logical_region(0).unwrap();
        let mut delta = slabs.logical_region(1).unwrap();
        let mut tape = slabs.logical_region(2).unwrap();

        let proj_t = bf16_tensor(device, &[m as u64, proj_w as u64], &proj);
        let conv_t = f32_tensor(device, &[qkv_ch as u64, C as u64], &conv);
        let rate_t = f32_tensor(device, &[nv as u64], &rate);
        let tb_t = f32_tensor(device, &[nv as u64], &time_bias);
        let rn_t = f32_tensor(device, &[(nv * dv) as u64], &rec_norm);
        let seg_t = i32_tensor(device, &[(b + 1) as u64, 2], &segments);
        let stop_t = i32_tensor(device, &[b as u64], &stop);
        let pb_t = i32_tensor(device, &[b as u64], &prev_bank);
        let pt_t = i32_tensor(device, &[b as u64], &prev_tape);
        let nb_t = i32_tensor(device, &[b as u64], &next_bank);
        let form_t = i32_tensor(device, &[0, nk as u64, p as u64], &[]);
        let spec = spec_on(
            device,
            &[
                ("NK", nk as u64),
                ("NV", nv as u64),
                ("DK", dk as u64),
                ("DV", dv as u64),
                ("P", p as u64),
                ("C", C as u64),
            ],
        );

        let out = if chunk {
            let kernel = declared::prepared(
                device,
                &delta_product_chunk::native_entry_with(delta_product_chunk::Elements {
                    A: Element::bf16(),
                    RN: Element::f32(),
                }),
                &spec,
            )
            .unwrap();
            kernel
                .call(
                    &charges,
                    delta_product_chunk::Args {
                        projection: &proj_t,
                        convolution: &conv_t,
                        rate: &rate_t,
                        time_bias: &tb_t,
                        recurrent_norm: &rn_t,
                        segments: &seg_t,
                        stop: &stop_t,
                        previous_bank: &pb_t,
                        previous_tape: &pt_t,
                        following_bank: &nb_t,
                        window: &mut window,
                        delta: &mut delta,
                        tape: &mut tape,
                        form: &form_t,
                        norm_epsilon: 1e-5,
                        epsilon: 1e-6,
                        decay_min,
                        grouped: false,
                        gate_function: 0,
                        slab_banks: S as u32,
                    },
                )
                .unwrap()
                .value
        } else {
            let kernel = declared::prepared(
                device,
                &delta_product_step::native_entry_with(delta_product_step::Elements {
                    A: Element::bf16(),
                    RN: Element::f32(),
                }),
                &spec,
            )
            .unwrap();
            kernel
                .call(
                    &charges,
                    delta_product_step::Args {
                        projection: &proj_t,
                        convolution: &conv_t,
                        rate: &rate_t,
                        time_bias: &tb_t,
                        recurrent_norm: &rn_t,
                        segments: &seg_t,
                        stop: &stop_t,
                        previous_bank: &pb_t,
                        previous_tape: &pt_t,
                        following_bank: &nb_t,
                        window: &mut window,
                        delta: &mut delta,
                        tape: &mut tape,
                        form: &form_t,
                        norm_epsilon: 1e-5,
                        epsilon: 1e-6,
                        decay_min,
                        grouped: false,
                        gate_function: 0,
                        slab_banks: S as u32,
                    },
                )
                .unwrap()
                .value
        };

        let delta_raw = slabs.region_rows(1, 0, S as u64).unwrap().read_to_host().unwrap();
        let delta_out: Vec<f32> = delta_raw
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        (read_bf16(&out), delta_out)
    };

    let (step_y, step_s) = run_entry(false);
    let (chunk_y, chunk_s) = run_entry(true);
    let tag = format!("delta_product {:?} DK={dk} DV={dv} dmin={decay_min}", device.backend());

    if let Some((ref_y, ref_s)) = oracle_out {
        assert_close(&format!("{tag} step y"), &step_y, &ref_y, 2e-2, 2e-2);
        assert_close(&format!("{tag} step delta"), &step_s, &ref_s, 1e-3, 1e-3);
        assert_close(&format!("{tag} chunk y"), &chunk_y, &ref_y, 2e-2, 2e-2);
        assert_close(&format!("{tag} chunk delta"), &chunk_s, &ref_s, 2e-3, 2e-3);
    } else {
        assert_close(&format!("{tag} chunk vs step y"), &chunk_y, &step_y, 3e-2, 2e-2);
        assert_close(&format!("{tag} chunk vs step delta"), &chunk_s, &step_s, 3e-3, 2e-3);
    }
}

#[test]
fn delta_product_step_and_chunk_match_oracle_and_real_widths() {
    for device in devices() {
        // Small oracle-checked square & rectangular cases (with decay_min clamp)
        run_delta_product_case(&device, 2, 4, 32, 32, 3, -1.0e30, true);
        run_delta_product_case(&device, 2, 4, 32, 64, 3, -20.0, true);
        // Wide stress shapes (`DK=128, DV=128/192`) step-vs-chunk parity
        // (Nano 95B and Flash 422B production weights use DK=128, DV=64).
        run_delta_product_case(&device, 2, 4, 128, 128, 3, -1.0e30, false);
        run_delta_product_case(&device, 2, 4, 128, 192, 3, -20.0, false);
    }
}

/// Verify that `decay_min` clamping is directly observable well above numerical
/// tolerance across both `delta_product_step` and `delta_product_chunk` (WY path,
/// `M = 12 > SEQUENTIAL_ROWS = 8`), using `decay_min = -0.5` (`exp(-0.5) ≈ 0.6065`)
/// against unclamped `log_decay ≈ -5.0` (`exp(-5.0) ≈ 0.0067`).
#[test]
fn delta_product_decay_min_floor_is_observable() {
    const NK: usize = 2;
    const NV: usize = 4;
    const DK: usize = 32;
    const DV: usize = 64;
    const P: usize = 3;
    const C: usize = 4;
    const S: usize = 4;
    const T: usize = 2;
    const M: usize = 12;
    const B: usize = 1;
    let qkv_ch = (1 + P) * NK * DK + P * NV * DV;
    let proj_w = qkv_ch + NV * DV + (1 + P) * NV;
    let win_rows = C - 1 + T;
    let tape_w = P * NV * DV + P * NK * DK + NV;

    let segments = vec![0i32, M as i32, M as i32, M as i32];
    let stop = vec![M as i32];
    let prev_bank = vec![1i32];
    let prev_tape = vec![0i32];
    let next_bank = vec![2i32];

    let proj = pattern(M * proj_w, 701, 1.0);
    let conv = pattern(qkv_ch * C, 702, 1.0);
    // rate = -1.0, time_bias = 5.0 -> rate * softplus(alpha + 5.0) ≈ -5.0,
    // so clamping at decay_min = -0.25 raises decay factor from ~0.0067 to ~0.7788.
    let rate = vec![-1.0f32; NV];
    let time_bias = vec![5.0f32; NV];
    let rec_norm = pattern(NV * DV, 703, 0.2)
        .into_iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();

    let mut init_win = vec![0.0f32; S * win_rows * qkv_ch];
    let mut init_delta = vec![0.0f32; S * NV * DV * DK];
    let init_tape = vec![0.0f32; S * T * tape_w];
    for (dst, src) in init_win[win_rows * qkv_ch..2 * win_rows * qkv_ch]
        .iter_mut()
        .zip(pattern(win_rows * qkv_ch, 704, 1.0))
    {
        *dst = bf16_round(src);
    }
    for (dst, src) in init_delta[NV * DV * DK..2 * NV * DV * DK]
        .iter_mut()
        .zip(pattern(NV * DV * DK, 705, 1.0))
    {
        *dst = src;
    }

    let oracle_for = |decay_min: f32| -> (Vec<f32>, Vec<f32>) {
        let (res, mutated) = interpret_full(
            "delta_product_step",
            &[("A", DType::BF16), ("RN", DType::F32)],
            vec![
                OracleArg::Bf16Tensor(vec![M, proj_w], proj.clone()),
                OracleArg::F32Tensor(vec![qkv_ch, C], conv.clone()),
                OracleArg::F32Tensor(vec![NV], rate.clone()),
                OracleArg::F32Tensor(vec![NV], time_bias.clone()),
                OracleArg::F32Tensor(vec![NV * DV], rec_norm.clone()),
                OracleArg::I32Tensor(vec![B + 1, 2], segments.clone()),
                OracleArg::I32Tensor(vec![B], stop.clone()),
                OracleArg::I32Tensor(vec![B], prev_bank.clone()),
                OracleArg::I32Tensor(vec![B], prev_tape.clone()),
                OracleArg::I32Tensor(vec![B], next_bank.clone()),
                OracleArg::Bf16Tensor(vec![S, win_rows, qkv_ch], init_win.clone()),
                OracleArg::F32Tensor(vec![S, NV, DV, DK], init_delta.clone()),
                OracleArg::F32Tensor(vec![S, T, tape_w], init_tape.clone()),
                OracleArg::I32Tensor(vec![0, NK, P], vec![]),
                OracleArg::F32(1e-5),
                OracleArg::F32(1e-6),
                OracleArg::F32(decay_min),
                OracleArg::Bool(false),
                OracleArg::I32(0),
                OracleArg::U32(S as u32),
            ],
        );
        let delta_ref = mutated
            .into_iter()
            .find(|(ord, _)| *ord == 11)
            .expect("delta mutated input")
            .1;
        (res[0].clone(), delta_ref)
    };

    let (clamped_ref_y, clamped_ref_s) = oracle_for(-0.25);
    let (unclamped_ref_y, unclamped_ref_s) = oracle_for(-1.0e30);
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let dy = max_diff(&clamped_ref_y, &unclamped_ref_y);
    let ds = max_diff(&clamped_ref_s, &unclamped_ref_s);
    assert!(
        dy > 0.05 && ds > 0.05,
        "oracle setup must make decay_min = -0.25 strongly observable (dy={dy}, ds={ds})"
    );

    let win_bytes: Vec<u8> = init_win
        .iter()
        .flat_map(|v| bf16_bits(*v).to_le_bytes())
        .collect();
    let delta_bytes: Vec<u8> = init_delta.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tape_bytes: Vec<u8> = init_tape.iter().flat_map(|v| v.to_le_bytes()).collect();

    for device in devices() {
        let proj_t = bf16_tensor(&device, &[M as u64, proj_w as u64], &proj);
        let conv_t = f32_tensor(&device, &[qkv_ch as u64, C as u64], &conv);
        let rate_t = f32_tensor(&device, &[NV as u64], &rate);
        let tb_t = f32_tensor(&device, &[NV as u64], &time_bias);
        let rn_t = f32_tensor(&device, &[(NV * DV) as u64], &rec_norm);
        let seg_t = i32_tensor(&device, &[(B + 1) as u64, 2], &segments);
        let stop_t = i32_tensor(&device, &[B as u64], &stop);
        let pb_t = i32_tensor(&device, &[B as u64], &prev_bank);
        let pt_t = i32_tensor(&device, &[B as u64], &prev_tape);
        let nb_t = i32_tensor(&device, &[B as u64], &next_bank);
        let form_t = i32_tensor(&device, &[0, NK as u64, P as u64], &[]);
        let spec = spec_on(
            &device,
            &[
                ("NK", NK as u64),
                ("NV", NV as u64),
                ("DK", DK as u64),
                ("DV", DV as u64),
                ("P", P as u64),
                ("C", C as u64),
            ],
        );
        let step_k = declared::prepared(
            &device,
            &delta_product_step::native_entry_with(delta_product_step::Elements {
                A: Element::bf16(),
                RN: Element::f32(),
            }),
            &spec,
        )
        .unwrap();
        let chunk_k = declared::prepared(
            &device,
            &delta_product_chunk::native_entry_with(delta_product_chunk::Elements {
                A: Element::bf16(),
                RN: Element::f32(),
            }),
            &spec,
        )
        .unwrap();

        let run = |chunk: bool, decay_min: f32| -> (Vec<f32>, Vec<f32>) {
            let charges = seismic::Charges::tally(&device);
            let slabs = common::slab_tensor(
                &device,
                S as u64,
                S as u64,
                &[
                    SlabRegion {
                        element: Element::bf16(),
                        row_shape: vec![win_rows as u64, qkv_ch as u64],
                    },
                    SlabRegion {
                        element: Element::f32(),
                        row_shape: vec![NV as u64, DV as u64, DK as u64],
                    },
                    SlabRegion {
                        element: Element::f32(),
                        row_shape: vec![T as u64, tape_w as u64],
                    },
                ],
            );
            assert_eq!(slabs.add_slab(SlabFill::Zeroed).unwrap(), 0);
            slabs.region_rows(0, 0, S as u64).unwrap().write_from_host(&win_bytes).unwrap();
            slabs.region_rows(1, 0, S as u64).unwrap().write_from_host(&delta_bytes).unwrap();
            slabs.region_rows(2, 0, S as u64).unwrap().write_from_host(&tape_bytes).unwrap();
            let mut window = slabs.logical_region(0).unwrap();
            let mut delta = slabs.logical_region(1).unwrap();
            let mut tape = slabs.logical_region(2).unwrap();
            let out = if chunk {
                chunk_k
                    .call(
                        &charges,
                        delta_product_chunk::Args {
                            projection: &proj_t,
                            convolution: &conv_t,
                            rate: &rate_t,
                            time_bias: &tb_t,
                            recurrent_norm: &rn_t,
                            segments: &seg_t,
                            stop: &stop_t,
                            previous_bank: &pb_t,
                            previous_tape: &pt_t,
                            following_bank: &nb_t,
                            window: &mut window,
                            delta: &mut delta,
                            tape: &mut tape,
                            form: &form_t,
                            norm_epsilon: 1e-5,
                            epsilon: 1e-6,
                            decay_min,
                            grouped: false,
                            gate_function: 0,
                            slab_banks: S as u32,
                        },
                    )
                    .unwrap()
                    .value
            } else {
                step_k
                    .call(
                        &charges,
                        delta_product_step::Args {
                            projection: &proj_t,
                            convolution: &conv_t,
                            rate: &rate_t,
                            time_bias: &tb_t,
                            recurrent_norm: &rn_t,
                            segments: &seg_t,
                            stop: &stop_t,
                            previous_bank: &pb_t,
                            previous_tape: &pt_t,
                            following_bank: &nb_t,
                            window: &mut window,
                            delta: &mut delta,
                            tape: &mut tape,
                            form: &form_t,
                            norm_epsilon: 1e-5,
                            epsilon: 1e-6,
                            decay_min,
                            grouped: false,
                            gate_function: 0,
                            slab_banks: S as u32,
                        },
                    )
                    .unwrap()
                    .value
            };
            let delta_out: Vec<f32> = slabs
                .region_rows(1, 0, S as u64)
                .unwrap()
                .read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect();
            (read_bf16(&out), delta_out)
        };

        let tag = format!("decay_min {:?}", device.backend());
        let (step_clamped_y, step_clamped_s) = run(false, -0.25);
        let (step_unclamped_y, step_unclamped_s) = run(false, -1.0e30);
        let (chunk_clamped_y, chunk_clamped_s) = run(true, -0.25);
        let (chunk_unclamped_y, chunk_unclamped_s) = run(true, -1.0e30);

        assert_close(&format!("{tag} step clamped y"), &step_clamped_y, &clamped_ref_y, 2e-2, 2e-2);
        assert_close(&format!("{tag} step clamped delta"), &step_clamped_s, &clamped_ref_s, 1e-3, 1e-3);
        assert_close(&format!("{tag} step unclamped y"), &step_unclamped_y, &unclamped_ref_y, 2e-2, 2e-2);
        assert_close(&format!("{tag} step unclamped delta"), &step_unclamped_s, &unclamped_ref_s, 1e-3, 1e-3);
        assert_close(&format!("{tag} chunk clamped y"), &chunk_clamped_y, &clamped_ref_y, 2e-2, 2e-2);
        assert_close(&format!("{tag} chunk clamped delta"), &chunk_clamped_s, &clamped_ref_s, 2e-3, 2e-3);
        assert_close(&format!("{tag} chunk unclamped y"), &chunk_unclamped_y, &unclamped_ref_y, 2e-2, 2e-2);
        assert_close(&format!("{tag} chunk unclamped delta"), &chunk_unclamped_s, &unclamped_ref_s, 2e-3, 2e-3);

        assert!(
            max_diff(&step_clamped_y, &step_unclamped_y) > 0.05,
            "{tag}: step y did not observe decay_min = -0.25 floor"
        );
        assert!(
            max_diff(&step_clamped_s, &step_unclamped_s) > 0.05,
            "{tag}: step delta did not observe decay_min = -0.25 floor"
        );
        assert!(
            max_diff(&chunk_clamped_y, &chunk_unclamped_y) > 0.05,
            "{tag}: chunk y did not observe decay_min = -0.25 floor"
        );
        assert!(
            max_diff(&chunk_clamped_s, &chunk_unclamped_s) > 0.05,
            "{tag}: chunk delta did not observe decay_min = -0.25 floor"
        );
    }
}

/// Produce a real rollback tape from a 4-row speculative batch through
/// `delta_product_step`, then replay rollback from that PRODUCED tape for
/// acceptance lengths `0, 1, 2, 3` (both `stop = 0, T = 4` -> total accepted
/// `0, 1, 2, 3` and `stop = 1, T = 3` -> total accepted `1, 2, 3, 4`) and
/// verify exact `delta`, `window` (`0..C-1`), and next-step output parity
/// against a clean serial 1-row-at-a-time run of the accepted prefix.
#[test]
fn delta_product_produced_tape_rollback_matches_serial() {
    const NK: usize = 2;
    const NV: usize = 4;
    const DK: usize = 32;
    const DV: usize = 64;
    const P: usize = 3;
    const C: usize = 4;
    const S: usize = 6;
    const BATCH: usize = 4;
    let qkv_ch = (1 + P) * NK * DK + P * NV * DV;
    let proj_w = qkv_ch + NV * DV + (1 + P) * NV;
    let tape_w = P * NV * DV + P * NK * DK + NV;
    let decay_min = -0.5f32;

    let batch_proj = pattern(BATCH * proj_w, 721, 0.35);
    let probe_proj = pattern(proj_w, 722, 0.35);
    let conv = pattern(qkv_ch * C, 723, 0.25);
    let rate: Vec<f32> = pattern(NV, 724, 0.4)
        .into_iter()
        .map(|v| -(v.abs() + 0.3))
        .collect();
    let time_bias = pattern(NV, 725, 0.5);
    let rec_norm: Vec<f32> = pattern(NV * DV, 726, 0.2)
        .into_iter()
        .map(|v| v + 1.0)
        .collect();

    let init_win_active: Vec<f32> = pattern((C - 1) * qkv_ch, 727, 0.2)
        .into_iter()
        .map(bf16_round)
        .collect();
    let init_delta_bank1 = pattern(NV * DV * DK, 728, 0.15);

    for device in devices() {
        let conv_t = f32_tensor(&device, &[qkv_ch as u64, C as u64], &conv);
        let rate_t = f32_tensor(&device, &[NV as u64], &rate);
        let tb_t = f32_tensor(&device, &[NV as u64], &time_bias);
        let rn_t = f32_tensor(&device, &[(NV * DV) as u64], &rec_norm);
        let form_t = i32_tensor(&device, &[0, NK as u64, P as u64], &[]);
        let batch_proj_t = bf16_tensor(&device, &[BATCH as u64, proj_w as u64], &batch_proj);
        let probe_proj_t = bf16_tensor(&device, &[1, proj_w as u64], &probe_proj);
        let row_proj_t: Vec<Tensor> = (0..BATCH)
            .map(|r| {
                bf16_tensor(
                    &device,
                    &[1, proj_w as u64],
                    &batch_proj[r * proj_w..(r + 1) * proj_w],
                )
            })
            .collect();

        let spec = spec_on(
            &device,
            &[
                ("NK", NK as u64),
                ("NV", NV as u64),
                ("DK", DK as u64),
                ("DV", DV as u64),
                ("P", P as u64),
                ("C", C as u64),
            ],
        );
        let step_k = declared::prepared(
            &device,
            &delta_product_step::native_entry_with(delta_product_step::Elements {
                A: Element::bf16(),
                RN: Element::f32(),
            }),
            &spec,
        )
        .unwrap();

        let seg_4_t = i32_tensor(&device, &[2, 2], &[0, BATCH as i32, BATCH as i32, BATCH as i32]);
        let seg_1_t = i32_tensor(&device, &[2, 2], &[0, 1, 1, 1]);
        let stop_1_t = i32_tensor(&device, &[1], &[1]);
        let zero_t = i32_tensor(&device, &[1], &[0]);

        for (stop_val, tape_cap) in [(0usize, 4usize), (1usize, 3usize)] {
            let win_rows = C - 1 + tape_cap;
            let mut init_win = vec![0.0f32; S * win_rows * qkv_ch];
            let mut init_delta = vec![0.0f32; S * NV * DV * DK];
            let init_tape = vec![0.0f32; S * tape_cap * tape_w];
            // Bank 1 holds the pre-batch active conv window (0..C-1) and state.
            let b1_win_off = win_rows * qkv_ch;
            init_win[b1_win_off..b1_win_off + (C - 1) * qkv_ch]
                .copy_from_slice(&init_win_active);
            init_delta[NV * DV * DK..2 * NV * DV * DK].copy_from_slice(&init_delta_bank1);

            let win_bytes: Vec<u8> = init_win
                .iter()
                .flat_map(|v| bf16_bits(*v).to_le_bytes())
                .collect();
            let delta_bytes: Vec<u8> = init_delta.iter().flat_map(|v| v.to_le_bytes()).collect();
            let tape_bytes: Vec<u8> = init_tape.iter().flat_map(|v| v.to_le_bytes()).collect();

            let make_slabs = || {
                let slabs = common::slab_tensor(
                    &device,
                    S as u64,
                    S as u64,
                    &[
                        SlabRegion {
                            element: Element::bf16(),
                            row_shape: vec![win_rows as u64, qkv_ch as u64],
                        },
                        SlabRegion {
                            element: Element::f32(),
                            row_shape: vec![NV as u64, DV as u64, DK as u64],
                        },
                        SlabRegion {
                            element: Element::f32(),
                            row_shape: vec![tape_cap as u64, tape_w as u64],
                        },
                    ],
                );
                assert_eq!(slabs.add_slab(SlabFill::Zeroed).unwrap(), 0);
                slabs.region_rows(0, 0, S as u64).unwrap().write_from_host(&win_bytes).unwrap();
                slabs.region_rows(1, 0, S as u64).unwrap().write_from_host(&delta_bytes).unwrap();
                slabs.region_rows(2, 0, S as u64).unwrap().write_from_host(&tape_bytes).unwrap();
                slabs
            };

            let read_bank_delta = |slabs: &seismic::SlabTensor, bank: u64| -> Vec<f32> {
                slabs
                    .region_rows(1, bank, 1)
                    .unwrap()
                    .read_to_host()
                    .unwrap()
                    .chunks_exact(4)
                    .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                    .collect()
            };
            let read_bank_active_win = |slabs: &seismic::SlabTensor, bank: u64| -> Vec<f32> {
                let all: Vec<f32> = slabs
                    .region_rows(0, bank, 1)
                    .unwrap()
                    .read_to_host()
                    .unwrap()
                    .chunks_exact(2)
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16))
                    .collect();
                all[..(C - 1) * qkv_ch].to_vec()
            };

            // 1. Run 4-row speculative batch (bank 1 -> bank 2) to PRODUCE the rollback tape.
            let verify_slabs = make_slabs();
            let mut v_win = verify_slabs.logical_region(0).unwrap();
            let mut v_delta = verify_slabs.logical_region(1).unwrap();
            let mut v_tape = verify_slabs.logical_region(2).unwrap();
            let stop_v_t = i32_tensor(&device, &[1], &[stop_val as i32]);
            let pb_1_t = i32_tensor(&device, &[1], &[1]);
            let nb_2_t = i32_tensor(&device, &[1], &[2]);
            let charges = seismic::Charges::tally(&device);
            let _ = step_k
                .call(
                    &charges,
                    delta_product_step::Args {
                        projection: &batch_proj_t,
                        convolution: &conv_t,
                        rate: &rate_t,
                        time_bias: &tb_t,
                        recurrent_norm: &rn_t,
                        segments: &seg_4_t,
                        stop: &stop_v_t,
                        previous_bank: &pb_1_t,
                        previous_tape: &zero_t,
                        following_bank: &nb_2_t,
                        window: &mut v_win,
                        delta: &mut v_delta,
                        tape: &mut v_tape,
                        form: &form_t,
                        norm_epsilon: 1e-6,
                        epsilon: 1e-5,
                        decay_min,
                        grouped: false,
                        gate_function: 0,
                        slab_banks: S as u32,
                    },
                )
                .unwrap();

            // 2. Replay rollback from bank 2's produced tape for replay = 0, 1, 2, 3.
            let pb_2_t = i32_tensor(&device, &[1], &[2]);
            let nb_3_t = i32_tensor(&device, &[1], &[3]);
            for replay in 0..=3usize {
                let accepted = stop_val + replay;
                let pt_replay_t = i32_tensor(&device, &[1], &[replay as i32]);
                let rb_out = step_k
                    .call(
                        &charges,
                        delta_product_step::Args {
                            projection: &probe_proj_t,
                            convolution: &conv_t,
                            rate: &rate_t,
                            time_bias: &tb_t,
                            recurrent_norm: &rn_t,
                            segments: &seg_1_t,
                            stop: &stop_1_t,
                            previous_bank: &pb_2_t,
                            previous_tape: &pt_replay_t,
                            following_bank: &nb_3_t,
                            window: &mut v_win,
                            delta: &mut v_delta,
                            tape: &mut v_tape,
                            form: &form_t,
                            norm_epsilon: 1e-6,
                            epsilon: 1e-5,
                            decay_min,
                            grouped: false,
                            gate_function: 0,
                            slab_banks: S as u32,
                        },
                    )
                    .unwrap()
                    .value;
                let rb_y = read_bf16(&rb_out);
                let rb_delta = read_bank_delta(&verify_slabs, 3);
                let rb_win = read_bank_active_win(&verify_slabs, 3);

                // 3. Clean serial run of `accepted` rows from bank 1, then probe_proj -> bank 3.
                let serial_slabs = make_slabs();
                let mut s_win = serial_slabs.logical_region(0).unwrap();
                let mut s_delta = serial_slabs.logical_region(1).unwrap();
                let mut s_tape = serial_slabs.logical_region(2).unwrap();
                let mut cur_bank = 1i32;
                for r in 0..accepted {
                    let next_bank = if cur_bank == 4 { 5 } else { 4 };
                    let pb_t = i32_tensor(&device, &[1], &[cur_bank]);
                    let nb_t = i32_tensor(&device, &[1], &[next_bank]);
                    let _ = step_k
                        .call(
                            &charges,
                            delta_product_step::Args {
                                projection: &row_proj_t[r],
                                convolution: &conv_t,
                                rate: &rate_t,
                                time_bias: &tb_t,
                                recurrent_norm: &rn_t,
                                segments: &seg_1_t,
                                stop: &stop_1_t,
                                previous_bank: &pb_t,
                                previous_tape: &zero_t,
                                following_bank: &nb_t,
                                window: &mut s_win,
                                delta: &mut s_delta,
                                tape: &mut s_tape,
                                form: &form_t,
                                norm_epsilon: 1e-6,
                                epsilon: 1e-5,
                                decay_min,
                                grouped: false,
                                gate_function: 0,
                                slab_banks: S as u32,
                            },
                        )
                        .unwrap();
                    cur_bank = next_bank;
                }
                let pb_final_t = i32_tensor(&device, &[1], &[cur_bank]);
                let ser_out = step_k
                    .call(
                        &charges,
                        delta_product_step::Args {
                            projection: &probe_proj_t,
                            convolution: &conv_t,
                            rate: &rate_t,
                            time_bias: &tb_t,
                            recurrent_norm: &rn_t,
                            segments: &seg_1_t,
                            stop: &stop_1_t,
                            previous_bank: &pb_final_t,
                            previous_tape: &zero_t,
                            following_bank: &nb_3_t,
                            window: &mut s_win,
                            delta: &mut s_delta,
                            tape: &mut s_tape,
                            form: &form_t,
                            norm_epsilon: 1e-6,
                            epsilon: 1e-5,
                            decay_min,
                            grouped: false,
                            gate_function: 0,
                            slab_banks: S as u32,
                        },
                    )
                    .unwrap()
                    .value;
                let ser_y = read_bf16(&ser_out);
                let ser_delta = read_bank_delta(&serial_slabs, 3);
                let ser_win = read_bank_active_win(&serial_slabs, 3);

                let tag = format!(
                    "produced_tape_rollback {:?} stop={stop_val} replay={replay} acc={accepted}",
                    device.backend()
                );
                assert_close(&format!("{tag} y"), &rb_y, &ser_y, 1e-2, 1e-2);
                assert_close(&format!("{tag} delta"), &rb_delta, &ser_delta, 1e-4, 1e-4);
                assert_close(&format!("{tag} window"), &rb_win, &ser_win, 1e-5, 1e-5);
            }
        }
    }
}

/// Produce a real rollback tape from a 4-row speculative batch through
/// Metal's `delta_product_project_convolved` + `delta_product_step_convolved`
/// (`M = 4 >= 3` prepared path), then replay rollback from that PRODUCED tape
/// on a follow-up token (`M = 1 < 3` direct path) for acceptance lengths
/// `0, 1, 2, 3` (`stop = 0, T = 4`) and `1, 2, 3, 4` (`stop = 1, T = 3`),
/// verifying `delta`, active `window`, and next-step output parity against a
/// clean serial run.
#[cfg(target_os = "macos")]
#[test]
fn delta_product_convolved_produced_tape_rollback_matches_serial() {
    let device = devices()
        .into_iter()
        .find(|d| d.backend() == BackendName::Metal)
        .expect("Metal device available on macOS");

    const H: usize = 128;
    const NK: usize = 2;
    const NV: usize = 4;
    const DK: usize = 32;
    const DV: usize = 64;
    const P: usize = 3;
    const C: usize = 4;
    const S: usize = 6;
    const BATCH: usize = 4;
    let qkv_ch = (1 + P) * NK * DK + P * NV * DV;
    let gate_cols = NV * DV;
    let tape_w = P * NV * DV + P * NK * DK + NV;
    let decay_min = -0.5f32;

    let norm: Vec<f32> = pattern(H, 741, 0.3).into_iter().map(|v| v + 1.0).collect();
    let qkv_w = pattern(qkv_ch * H, 742, 0.2);
    let gate_w = pattern(gate_cols * H, 743, 0.2);
    let alpha_w = pattern(NV * H, 744, 0.2);
    let beta_w = pattern(P * NV * H, 745, 0.2);
    let conv = pattern(qkv_ch * C, 746, 0.3);
    let rate: Vec<f32> = pattern(NV, 747, 0.5)
        .into_iter()
        .map(|v| -(v.abs() + 0.2))
        .collect();
    let time_bias = pattern(NV, 748, 0.2);
    let rec_norm: Vec<f32> = pattern(NV * DV, 749, 0.2).into_iter().map(|v| v + 1.0).collect();

    let batch_hidden = pattern(BATCH * H, 750, 0.8);
    let probe_hidden = pattern(H, 751, 0.8);
    let init_win_active: Vec<f32> = pattern((C - 1) * qkv_ch, 752, 0.15)
        .into_iter()
        .map(bf16_round)
        .collect();
    let init_delta_bank1 = pattern(NV * DV * DK, 753, 0.1);

    let norm_t = f32_tensor(&device, &[H as u64], &norm);
    let qkv_w_t = bf16_tensor(&device, &[qkv_ch as u64, H as u64], &qkv_w);
    let gate_w_t = bf16_tensor(&device, &[gate_cols as u64, H as u64], &gate_w);
    let alpha_w_t = bf16_tensor(&device, &[NV as u64, H as u64], &alpha_w);
    let beta_w_t = bf16_tensor(&device, &[(P * NV) as u64, H as u64], &beta_w);
    let conv_t = f32_tensor(&device, &[qkv_ch as u64, C as u64], &conv);
    let rate_t = f32_tensor(&device, &[NV as u64], &rate);
    let tb_t = f32_tensor(&device, &[NV as u64], &time_bias);
    let rn_t = f32_tensor(&device, &[(NV * DV) as u64], &rec_norm);
    let project_form_t = i32_tensor(&device, &[0, NK as u64, DK as u64, P as u64], &[]);
    let state_form_t = i32_tensor(&device, &[0, NK as u64, P as u64], &[]);
    let batch_hidden_t = f32_tensor(&device, &[BATCH as u64, H as u64], &batch_hidden);
    let probe_hidden_t = f32_tensor(&device, &[1, H as u64], &probe_hidden);
    let row_hidden_t: Vec<Tensor> = (0..BATCH)
        .map(|r| f32_tensor(&device, &[1, H as u64], &batch_hidden[r * H..(r + 1) * H]))
        .collect();

    let proj_conv_spec = spec_on(
        &device,
        &[
            ("H", H as u64),
            ("PT", 1),
            ("NM", H as u64),
            ("NK", NK as u64),
            ("NV", NV as u64),
            ("DK", DK as u64),
            ("DV", DV as u64),
            ("P", P as u64),
            ("C", C as u64),
        ],
    );
    let step_conv_spec = spec_on(
        &device,
        &[
            ("NK", NK as u64),
            ("NV", NV as u64),
            ("DK", DK as u64),
            ("DV", DV as u64),
            ("P", P as u64),
        ],
    );
    let proj_conv_k = declared::prepared(
        &device,
        &delta_product_project_convolved::native_entry_with(
            delta_product_project_convolved::Elements {
                A: Element::bf16(),
                NW: Element::f32(),
                QW: Element::bf16(),
                GW: Element::bf16(),
                AW: Element::bf16(),
                BW: Element::bf16(),
            },
        ),
        &proj_conv_spec,
    )
    .unwrap();
    let step_conv_k = declared::prepared(
        &device,
        &delta_product_step_convolved::native_entry_with(delta_product_step_convolved::Elements {
            A: Element::bf16(),
            RN: Element::f32(),
        }),
        &step_conv_spec,
    )
    .unwrap();

    let seg_4_t = i32_tensor(&device, &[2, 2], &[0, BATCH as i32, BATCH as i32, BATCH as i32]);
    let seg_1_t = i32_tensor(&device, &[2, 2], &[0, 1, 1, 1]);
    let stop_1_t = i32_tensor(&device, &[1], &[1]);
    let zero_t = i32_tensor(&device, &[1], &[0]);
    let pb_1_t = i32_tensor(&device, &[1], &[1]);
    let pb_2_t = i32_tensor(&device, &[1], &[2]);
    let nb_2_t = i32_tensor(&device, &[1], &[2]);
    let nb_3_t = i32_tensor(&device, &[1], &[3]);

    for (stop_val, tape_cap) in [(0usize, 4usize), (1usize, 3usize)] {
        let win_rows = C - 1 + tape_cap;
        let mut init_win = vec![0.0f32; S * win_rows * qkv_ch];
        let mut init_delta = vec![0.0f32; S * NV * DV * DK];
        let init_tape = vec![0.0f32; S * tape_cap * tape_w];
        let b1_win_off = win_rows * qkv_ch;
        init_win[b1_win_off..b1_win_off + (C - 1) * qkv_ch].copy_from_slice(&init_win_active);
        init_delta[NV * DV * DK..2 * NV * DV * DK].copy_from_slice(&init_delta_bank1);

        let win_bytes: Vec<u8> = init_win
            .iter()
            .flat_map(|v| bf16_bits(*v).to_le_bytes())
            .collect();
        let delta_bytes: Vec<u8> = init_delta.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tape_bytes: Vec<u8> = init_tape.iter().flat_map(|v| v.to_le_bytes()).collect();

        let make_slabs = || {
            let slabs = common::slab_tensor(
                &device,
                S as u64,
                S as u64,
                &[
                    SlabRegion {
                        element: Element::bf16(),
                        row_shape: vec![win_rows as u64, qkv_ch as u64],
                    },
                    SlabRegion {
                        element: Element::f32(),
                        row_shape: vec![NV as u64, DV as u64, DK as u64],
                    },
                    SlabRegion {
                        element: Element::f32(),
                        row_shape: vec![tape_cap as u64, tape_w as u64],
                    },
                ],
            );
            assert_eq!(slabs.add_slab(SlabFill::Zeroed).unwrap(), 0);
            slabs.region_rows(0, 0, S as u64).unwrap().write_from_host(&win_bytes).unwrap();
            slabs.region_rows(1, 0, S as u64).unwrap().write_from_host(&delta_bytes).unwrap();
            slabs.region_rows(2, 0, S as u64).unwrap().write_from_host(&tape_bytes).unwrap();
            slabs
        };

        let read_bank_delta = |slabs: &seismic::SlabTensor, bank: u64| -> Vec<f32> {
            slabs
                .region_rows(1, bank, 1)
                .unwrap()
                .read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect()
        };
        let read_bank_active_win = |slabs: &seismic::SlabTensor, bank: u64| -> Vec<f32> {
            let all: Vec<f32> = slabs
                .region_rows(0, bank, 1)
                .unwrap()
                .read_to_host()
                .unwrap()
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16))
                .collect();
            all[..(C - 1) * qkv_ch].to_vec()
        };

        let charges = seismic::Charges::tally(&device);
        let verify_slabs = make_slabs();
        let mut v_win = verify_slabs.logical_region(0).unwrap();
        let mut v_delta = verify_slabs.logical_region(1).unwrap();
        let mut v_tape = verify_slabs.logical_region(2).unwrap();
        let stop_v_t = i32_tensor(&device, &[1], &[stop_val as i32]);

        // 1. Produce real rollback tape via 4-row convolved projection + step (bank 1 -> bank 2).
        let v_proj = proj_conv_k
            .call(
                &charges,
                delta_product_project_convolved::Args {
                    hidden: &batch_hidden_t,
                    input_norm: &norm_t,
                    qkv_weight: &qkv_w_t,
                    gate_weight: &gate_w_t,
                    alpha_weight: &alpha_w_t,
                    beta_weight: &beta_w_t,
                    convolution: &conv_t,
                    segments: &seg_4_t,
                    stop: &stop_v_t,
                    previous_bank: &pb_1_t,
                    previous_tape: &zero_t,
                    following_bank: &nb_2_t,
                    window: &mut v_win,
                    form: &project_form_t,
                    epsilon: 1e-5,
                    slab_banks: S as u32,
                },
            )
            .unwrap();
        let _ = step_conv_k
            .call(
                &charges,
                delta_product_step_convolved::Args {
                    projection: &v_proj.r0,
                    convolved: &v_proj.r1,
                    rate: &rate_t,
                    time_bias: &tb_t,
                    recurrent_norm: &rn_t,
                    segments: &seg_4_t,
                    stop: &stop_v_t,
                    previous_bank: &pb_1_t,
                    previous_tape: &zero_t,
                    following_bank: &nb_2_t,
                    delta: &mut v_delta,
                    tape: &mut v_tape,
                    form: &state_form_t,
                    norm_epsilon: 1e-6,
                    epsilon: 1e-5,
                    decay_min,
                    grouped: true,
                    gate_function: 0,
                    slab_banks: S as u32,
                },
            )
            .unwrap();

        // 2. Replay rollback from bank 2's produced tape for replay = 0, 1, 2, 3.
        for replay in 0..=3usize {
            let accepted = stop_val + replay;
            let pt_replay_t = i32_tensor(&device, &[1], &[replay as i32]);
            let rb_proj = proj_conv_k
                .call(
                    &charges,
                    delta_product_project_convolved::Args {
                        hidden: &probe_hidden_t,
                        input_norm: &norm_t,
                        qkv_weight: &qkv_w_t,
                        gate_weight: &gate_w_t,
                        alpha_weight: &alpha_w_t,
                        beta_weight: &beta_w_t,
                        convolution: &conv_t,
                        segments: &seg_1_t,
                        stop: &stop_1_t,
                        previous_bank: &pb_2_t,
                        previous_tape: &pt_replay_t,
                        following_bank: &nb_3_t,
                        window: &mut v_win,
                        form: &project_form_t,
                        epsilon: 1e-5,
                        slab_banks: S as u32,
                    },
                )
                .unwrap();
            let rb_out = step_conv_k
                .call(
                    &charges,
                    delta_product_step_convolved::Args {
                        projection: &rb_proj.r0,
                        convolved: &rb_proj.r1,
                        rate: &rate_t,
                        time_bias: &tb_t,
                        recurrent_norm: &rn_t,
                        segments: &seg_1_t,
                        stop: &stop_1_t,
                        previous_bank: &pb_2_t,
                        previous_tape: &pt_replay_t,
                        following_bank: &nb_3_t,
                        delta: &mut v_delta,
                        tape: &mut v_tape,
                        form: &state_form_t,
                        norm_epsilon: 1e-6,
                        epsilon: 1e-5,
                        decay_min,
                        grouped: true,
                        gate_function: 0,
                        slab_banks: S as u32,
                    },
                )
                .unwrap()
                .value;
            let rb_y = read_bf16(&rb_out);
            let rb_delta = read_bank_delta(&verify_slabs, 3);
            let rb_win = read_bank_active_win(&verify_slabs, 3);

            // 3. Clean serial run of `accepted` rows, then probe_hidden -> bank 3.
            let serial_slabs = make_slabs();
            let mut s_win = serial_slabs.logical_region(0).unwrap();
            let mut s_delta = serial_slabs.logical_region(1).unwrap();
            let mut s_tape = serial_slabs.logical_region(2).unwrap();
            let mut cur_bank = 1i32;
            for r in 0..accepted {
                let next_bank = if cur_bank == 4 { 5 } else { 4 };
                let pb_t = i32_tensor(&device, &[1], &[cur_bank]);
                let nb_t = i32_tensor(&device, &[1], &[next_bank]);
                let p_out = proj_conv_k
                    .call(
                        &charges,
                        delta_product_project_convolved::Args {
                            hidden: &row_hidden_t[r],
                            input_norm: &norm_t,
                            qkv_weight: &qkv_w_t,
                            gate_weight: &gate_w_t,
                            alpha_weight: &alpha_w_t,
                            beta_weight: &beta_w_t,
                            convolution: &conv_t,
                            segments: &seg_1_t,
                            stop: &stop_1_t,
                            previous_bank: &pb_t,
                            previous_tape: &zero_t,
                            following_bank: &nb_t,
                            window: &mut s_win,
                            form: &project_form_t,
                            epsilon: 1e-5,
                            slab_banks: S as u32,
                        },
                    )
                    .unwrap();
                let _ = step_conv_k
                    .call(
                        &charges,
                        delta_product_step_convolved::Args {
                            projection: &p_out.r0,
                            convolved: &p_out.r1,
                            rate: &rate_t,
                            time_bias: &tb_t,
                            recurrent_norm: &rn_t,
                            segments: &seg_1_t,
                            stop: &stop_1_t,
                            previous_bank: &pb_t,
                            previous_tape: &zero_t,
                            following_bank: &nb_t,
                            delta: &mut s_delta,
                            tape: &mut s_tape,
                            form: &state_form_t,
                            norm_epsilon: 1e-6,
                            epsilon: 1e-5,
                            decay_min,
                            grouped: true,
                            gate_function: 0,
                            slab_banks: S as u32,
                        },
                    )
                    .unwrap();
                cur_bank = next_bank;
            }
            let pb_final_t = i32_tensor(&device, &[1], &[cur_bank]);
            let ser_proj = proj_conv_k
                .call(
                    &charges,
                    delta_product_project_convolved::Args {
                        hidden: &probe_hidden_t,
                        input_norm: &norm_t,
                        qkv_weight: &qkv_w_t,
                        gate_weight: &gate_w_t,
                        alpha_weight: &alpha_w_t,
                        beta_weight: &beta_w_t,
                        convolution: &conv_t,
                        segments: &seg_1_t,
                        stop: &stop_1_t,
                        previous_bank: &pb_final_t,
                        previous_tape: &zero_t,
                        following_bank: &nb_3_t,
                        window: &mut s_win,
                        form: &project_form_t,
                        epsilon: 1e-5,
                        slab_banks: S as u32,
                    },
                )
                .unwrap();
            let ser_out = step_conv_k
                .call(
                    &charges,
                    delta_product_step_convolved::Args {
                        projection: &ser_proj.r0,
                        convolved: &ser_proj.r1,
                        rate: &rate_t,
                        time_bias: &tb_t,
                        recurrent_norm: &rn_t,
                        segments: &seg_1_t,
                        stop: &stop_1_t,
                        previous_bank: &pb_final_t,
                        previous_tape: &zero_t,
                        following_bank: &nb_3_t,
                        delta: &mut s_delta,
                        tape: &mut s_tape,
                        form: &state_form_t,
                        norm_epsilon: 1e-6,
                        epsilon: 1e-5,
                        decay_min,
                        grouped: true,
                        gate_function: 0,
                        slab_banks: S as u32,
                    },
                )
                .unwrap()
                .value;
            let ser_y = read_bf16(&ser_out);
            let ser_delta = read_bank_delta(&serial_slabs, 3);
            let ser_win = read_bank_active_win(&serial_slabs, 3);

            let tag = format!(
                "convolved_produced_tape_rollback stop={stop_val} replay={replay} acc={accepted}"
            );
            assert_close(&format!("{tag} y"), &rb_y, &ser_y, 2e-2, 2e-2);
            assert_close(&format!("{tag} delta"), &rb_delta, &ser_delta, 2e-3, 2e-3);
            assert_close(&format!("{tag} window"), &rb_win, &ser_win, 2e-2, 2e-2);
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn delta_product_convolved_matches_step_on_metal() {
    let device = devices()
        .into_iter()
        .find(|d| d.backend() == BackendName::Metal)
        .expect("Metal device available on macOS");

    const H: usize = 128;
    const NK: usize = 2;
    const NV: usize = 4;
    const DK: usize = 32;
    const DV: usize = 64;
    const P: usize = 3;
    const C: usize = 4;
    const S: usize = 4;
    const T: usize = 2;
    let qkv_ch = (1 + P) * NK * DK + P * NV * DV;
    let gate_cols = NV * DV;
    let win_rows = C - 1 + T;
    let tape_w = P * NV * DV + P * NK * DK + NV;
    let decay_min = -20.0f32;

    let norm = pattern(H, 501, 0.3).into_iter().map(|v| v + 1.0).collect::<Vec<_>>();
    let qkv_w = pattern(qkv_ch * H, 502, 0.2);
    let gate_w = pattern(gate_cols * H, 503, 0.2);
    let alpha_w = pattern(NV * H, 504, 0.2);
    let beta_w = pattern(P * NV * H, 505, 0.2);
    let conv = pattern(qkv_ch * C, 506, 0.3);
    let rate: Vec<f32> = pattern(NV, 507, 0.5).into_iter().map(|v| -(v.abs() + 0.1)).collect();
    let time_bias = pattern(NV, 508, 0.2);
    let rec_norm: Vec<f32> = pattern(NV * DV, 509, 0.2).into_iter().map(|v| v + 1.0).collect();

    let mut init_win = vec![0.0f32; S * win_rows * qkv_ch];
    let mut init_delta = vec![0.0f32; S * NV * DV * DK];
    let mut init_tape = vec![0.0f32; S * T * tape_w];
    for (dst, src) in init_win[win_rows * qkv_ch..2 * win_rows * qkv_ch]
        .iter_mut()
        .zip(pattern(win_rows * qkv_ch, 510, 0.1))
    {
        *dst = src;
    }
    for (dst, src) in init_delta[NV * DV * DK..2 * NV * DV * DK]
        .iter_mut()
        .zip(pattern(NV * DV * DK, 511, 0.05))
    {
        *dst = src;
    }
    for (dst, src) in init_tape[T * tape_w..2 * T * tape_w]
        .iter_mut()
        .zip(pattern(T * tape_w, 512, 0.05))
    {
        *dst = src;
    }
    let win_bytes: Vec<u8> = init_win.iter().flat_map(|v| bf16_bits(*v).to_le_bytes()).collect();
    let delta_bytes: Vec<u8> = init_delta.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tape_bytes: Vec<u8> = init_tape.iter().flat_map(|v| v.to_le_bytes()).collect();

    let norm_t = f32_tensor(&device, &[H as u64], &norm);
    let qkv_w_t = bf16_tensor(&device, &[qkv_ch as u64, H as u64], &qkv_w);
    let gate_w_t = bf16_tensor(&device, &[gate_cols as u64, H as u64], &gate_w);
    let alpha_w_t = bf16_tensor(&device, &[NV as u64, H as u64], &alpha_w);
    let beta_w_t = bf16_tensor(&device, &[(P * NV) as u64, H as u64], &beta_w);
    let conv_t = f32_tensor(&device, &[qkv_ch as u64, C as u64], &conv);
    let rate_t = f32_tensor(&device, &[NV as u64], &rate);
    let tb_t = f32_tensor(&device, &[NV as u64], &time_bias);
    let rn_t = f32_tensor(&device, &[(NV * DV) as u64], &rec_norm);
    let project_form_t = i32_tensor(&device, &[0, NK as u64, DK as u64, P as u64], &[]);
    let state_form_t = i32_tensor(&device, &[0, NK as u64, P as u64], &[]);
    let empty_bound = f32_tensor(&device, &[0], &[]);

    let proj_spec = spec_on(
        &device,
        &[
            ("H", H as u64),
            ("PT", 1),
            ("NM", H as u64),
            ("NK", NK as u64),
            ("NV", NV as u64),
            ("DK", DK as u64),
            ("DV", DV as u64),
            ("P", P as u64),
            ("QB", 0),
            ("ZB", 0),
        ],
    );
    let proj_conv_spec = spec_on(
        &device,
        &[
            ("H", H as u64),
            ("PT", 1),
            ("NM", H as u64),
            ("NK", NK as u64),
            ("NV", NV as u64),
            ("DK", DK as u64),
            ("DV", DV as u64),
            ("P", P as u64),
            ("C", C as u64),
        ],
    );
    let step_spec = spec_on(
        &device,
        &[
            ("NK", NK as u64),
            ("NV", NV as u64),
            ("DK", DK as u64),
            ("DV", DV as u64),
            ("P", P as u64),
            ("C", C as u64),
        ],
    );
    let step_conv_spec = spec_on(
        &device,
        &[
            ("NK", NK as u64),
            ("NV", NV as u64),
            ("DK", DK as u64),
            ("DV", DV as u64),
            ("P", P as u64),
        ],
    );

    let proj_k = declared::prepared(
        &device,
        &delta_product_project::native_entry_with(delta_product_project::Elements {
            A: Element::bf16(),
            NW: Element::f32(),
            QW: Element::bf16(),
            GW: Element::bf16(),
            AW: Element::bf16(),
            BW: Element::bf16(),
        }),
        &proj_spec,
    )
    .unwrap();
    let proj_conv_k = declared::prepared(
        &device,
        &delta_product_project_convolved::native_entry_with(
            delta_product_project_convolved::Elements {
                A: Element::bf16(),
                NW: Element::f32(),
                QW: Element::bf16(),
                GW: Element::bf16(),
                AW: Element::bf16(),
                BW: Element::bf16(),
            },
        ),
        &proj_conv_spec,
    )
    .unwrap();
    let step_k = declared::prepared(
        &device,
        &delta_product_step::native_entry_with(delta_product_step::Elements {
            A: Element::bf16(),
            RN: Element::f32(),
        }),
        &step_spec,
    )
    .unwrap();
    let step_conv_k = declared::prepared(
        &device,
        &delta_product_step_convolved::native_entry_with(delta_product_step_convolved::Elements {
            A: Element::bf16(),
            RN: Element::f32(),
        }),
        &step_conv_spec,
    )
    .unwrap();

    // Case 1: M = 1 (single-row decode with prior tape replay, exercises M < 3 path)
    // Case 2: M = 4 (multi-slot verify/tape rewind, exercises M >= 3 prepare + prepared path)
    let cases: &[(&str, usize, usize, &[i32], &[i32], &[i32], &[i32], &[i32])] = &[
        ("M=1 decode", 1, 1, &[0, 1, 1, 1], &[1], &[1], &[1], &[2]),
        ("M=4 verify", 4, 2, &[0, 3, 3, 4, 4, 4], &[1, 1], &[0, 1], &[0, 1], &[2, 3]),
    ];

    for &(name, m, b, segments, stop, prev_bank, prev_tape, next_bank) in cases {
        let hidden = pattern(m * H, 520 + m as u32, 1.0);
        let hidden_t = f32_tensor(&device, &[m as u64, H as u64], &hidden);
        let seg_t = i32_tensor(&device, &[(b + 1) as u64, 2], segments);
        let stop_t = i32_tensor(&device, &[b as u64], stop);
        let pb_t = i32_tensor(&device, &[b as u64], prev_bank);
        let pt_t = i32_tensor(&device, &[b as u64], prev_tape);
        let nb_t = i32_tensor(&device, &[b as u64], next_bank);

        let make_slabs = || {
            let slabs = common::slab_tensor(
                &device,
                S as u64,
                S as u64,
                &[
                    SlabRegion {
                        element: Element::bf16(),
                        row_shape: vec![win_rows as u64, qkv_ch as u64],
                    },
                    SlabRegion {
                        element: Element::f32(),
                        row_shape: vec![NV as u64, DV as u64, DK as u64],
                    },
                    SlabRegion {
                        element: Element::f32(),
                        row_shape: vec![T as u64, tape_w as u64],
                    },
                ],
            );
            assert_eq!(slabs.add_slab(SlabFill::Zeroed).unwrap(), 0);
            slabs.region_rows(0, 0, S as u64).unwrap().write_from_host(&win_bytes).unwrap();
            slabs.region_rows(1, 0, S as u64).unwrap().write_from_host(&delta_bytes).unwrap();
            slabs.region_rows(2, 0, S as u64).unwrap().write_from_host(&tape_bytes).unwrap();
            slabs
        };
        let read_f32_region = |slabs: &seismic::SlabTensor, region: usize| -> Vec<f32> {
            slabs
                .region_rows(region, 0, S as u64)
                .unwrap()
                .read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect()
        };

        // Reference: delta_product_project + delta_product_step
        let ref_slabs = make_slabs();
        let mut ref_win = ref_slabs.logical_region(0).unwrap();
        let mut ref_delta = ref_slabs.logical_region(1).unwrap();
        let mut ref_tape = ref_slabs.logical_region(2).unwrap();
        let charges = seismic::Charges::tally(&device);
        let ref_proj = proj_k
            .call(
                &charges,
                delta_product_project::Args {
                    hidden: &hidden_t,
                    input_norm: &norm_t,
                    qkv_weight: &qkv_w_t,
                    gate_weight: &gate_w_t,
                    alpha_weight: &alpha_w_t,
                    beta_weight: &beta_w_t,
                    form: &project_form_t,
                    epsilon: 1e-5,
                    qkv_bound: &empty_bound,
                    gate_bound: &empty_bound,
                },
            )
            .unwrap()
            .value;
        let ref_gated = step_k
            .call(
                &charges,
                delta_product_step::Args {
                    projection: &ref_proj,
                    convolution: &conv_t,
                    rate: &rate_t,
                    time_bias: &tb_t,
                    recurrent_norm: &rn_t,
                    segments: &seg_t,
                    stop: &stop_t,
                    previous_bank: &pb_t,
                    previous_tape: &pt_t,
                    following_bank: &nb_t,
                    window: &mut ref_win,
                    delta: &mut ref_delta,
                    tape: &mut ref_tape,
                    form: &state_form_t,
                    norm_epsilon: 1e-6,
                    epsilon: 1e-5,
                    decay_min,
                    grouped: true,
                    gate_function: 0,
                    slab_banks: S as u32,
                },
            )
            .unwrap()
            .value;

        // Convolved: delta_product_project_convolved + delta_product_step_convolved
        let conv_slabs = make_slabs();
        let mut conv_win = conv_slabs.logical_region(0).unwrap();
        let mut conv_delta = conv_slabs.logical_region(1).unwrap();
        let mut conv_tape = conv_slabs.logical_region(2).unwrap();
        let conv_proj = proj_conv_k
            .call(
                &charges,
                delta_product_project_convolved::Args {
                    hidden: &hidden_t,
                    input_norm: &norm_t,
                    qkv_weight: &qkv_w_t,
                    gate_weight: &gate_w_t,
                    alpha_weight: &alpha_w_t,
                    beta_weight: &beta_w_t,
                    convolution: &conv_t,
                    segments: &seg_t,
                    stop: &stop_t,
                    previous_bank: &pb_t,
                    previous_tape: &pt_t,
                    following_bank: &nb_t,
                    window: &mut conv_win,
                    form: &project_form_t,
                    epsilon: 1e-5,
                    slab_banks: S as u32,
                },
            )
            .unwrap();
        let conv_gated = step_conv_k
            .call(
                &charges,
                delta_product_step_convolved::Args {
                    projection: &conv_proj.r0,
                    convolved: &conv_proj.r1,
                    rate: &rate_t,
                    time_bias: &tb_t,
                    recurrent_norm: &rn_t,
                    segments: &seg_t,
                    stop: &stop_t,
                    previous_bank: &pb_t,
                    previous_tape: &pt_t,
                    following_bank: &nb_t,
                    delta: &mut conv_delta,
                    tape: &mut conv_tape,
                    form: &state_form_t,
                    norm_epsilon: 1e-6,
                    epsilon: 1e-5,
                    decay_min,
                    grouped: true,
                    gate_function: 0,
                    slab_banks: S as u32,
                },
            )
            .unwrap()
            .value;

        assert_close(
            &format!("{name} gated"),
            &read_bf16(&conv_gated),
            &read_bf16(&ref_gated),
            1e-2,
            1e-2,
        );
        assert_close(
            &format!("{name} delta"),
            &read_f32_region(&conv_slabs, 1),
            &read_f32_region(&ref_slabs, 1),
            1e-3,
            1e-3,
        );
        assert_close(
            &format!("{name} tape"),
            &read_f32_region(&conv_slabs, 2),
            &read_f32_region(&ref_slabs, 2),
            1e-3,
            1e-3,
        );
        let ref_win_raw = ref_slabs.region_rows(0, 0, S as u64).unwrap().read_to_host().unwrap();
        let conv_win_raw = conv_slabs.region_rows(0, 0, S as u64).unwrap().read_to_host().unwrap();
        let ref_win_f32: Vec<f32> = ref_win_raw
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect();
        let conv_win_f32: Vec<f32> = conv_win_raw
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect();
        assert_close(&format!("{name} window"), &conv_win_f32, &ref_win_f32, 1e-2, 1e-2);
    }
}

#[test]
fn routed_select_logit_bias_score_matches_portable_oracle() {
    const M: usize = 3;
    const H: usize = 64;
    const E: usize = 16;
    const K: usize = 4;

    let residual = pattern(M * H, 301, 1.0);
    let norm = pattern(H, 302, 0.2).into_iter().map(|v| v + 1.0).collect::<Vec<_>>();
    let router = pattern(E * H, 303, 0.8);
    // Large biases that invert ranking between logit+bias (score=3) vs sigmoid(logit)+bias (score=1).
    let bias: Vec<f32> = (0..E).map(|e| if e % 4 == 0 { 2.5 } else { -0.5 }).collect();

    let (_res, mutated) = interpret_full(
        "routed_select",
        &[("A", DType::BF16), ("NW", DType::F32), ("RNW", DType::F32), ("RW", DType::F32)],
        vec![
            OracleArg::F32Tensor(vec![M, H], residual.clone()),
            OracleArg::F32Tensor(vec![H], norm.clone()),
            OracleArg::F32Tensor(vec![H], norm.clone()),
            OracleArg::F32Tensor(vec![E, H], router.clone()),
            OracleArg::F32Tensor(vec![E], bias.clone()),
            OracleArg::F32Tensor(vec![0], vec![]),
            OracleArg::I32Tensor(vec![0], vec![]),
            OracleArg::F32Tensor(vec![0], vec![]),
            OracleArg::I32Tensor(vec![M, K], vec![0; M * K]),
            OracleArg::F32Tensor(vec![M, K], vec![0.0; M * K]),
            OracleArg::F32(1e-6),
            OracleArg::I32(3),
            OracleArg::I32(1),
            OracleArg::F32(1e-6),
            OracleArg::F32(1.0),
        ],
    );
    // ordinals 8 = routes, 9 = weights
    let oracle_routes: Vec<i32> = mutated
        .iter()
        .find(|(ord, _)| *ord == 8)
        .expect("routes mutated input")
        .1
        .iter()
        .map(|&v| v as i32)
        .collect();
    let oracle_weights = &mutated
        .iter()
        .find(|(ord, _)| *ord == 9)
        .expect("weights mutated input")
        .1;

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let spec = spec_on(
            &device,
            &[
                ("H", H as u64),
                ("E", E as u64),
                ("K", K as u64),
                ("ES", 0),
                ("MB", 0),
            ],
        );
        let kernel = declared::prepared(
            &device,
            &routed_select::native_entry_with(routed_select::Elements {
                A: Element::bf16(),
                NW: Element::f32(),
                RNW: Element::f32(),
                RW: Element::f32(),
            }),
            &spec,
        )
        .unwrap();
        let mut routes = i32_tensor(&device, &[M as u64, K as u64], &vec![0; M * K]);
        let mut weights = f32_tensor(&device, &[M as u64, K as u64], &vec![0.0; M * K]);
        let norm_t = f32_tensor(&device, &[H as u64], &norm);
        let empty_f = f32_tensor(&device, &[0], &[]);
        let empty_i = i32_tensor(&device, &[0], &[]);
        kernel
            .call(
                &charges,
                routed_select::Args {
                    residual: &f32_tensor(&device, &[M as u64, H as u64], &residual),
                    norm: &norm_t,
                    router_norm: &norm_t,
                    router: &f32_tensor(&device, &[E as u64, H as u64], &router),
                    bias: &f32_tensor(&device, &[E as u64], &bias),
                    media_bias: &empty_f,
                    media_mask: &empty_i,
                    expert_scale: &empty_f,
                    routes: &mut routes,
                    weights: &mut weights,
                    epsilon: 1e-6,
                    score: 3,
                    normalization: 1,
                    normalization_epsilon: 1e-6,
                    scale: 1.0,
                },
            )
            .unwrap();
        let tag = format!("routed_select score=3 {:?}", device.backend());
        assert_eq!(read_i32(&routes), oracle_routes, "{tag} routes");
        assert_close(&format!("{tag} weights"), &read_f32(&weights), oracle_weights, 1e-4, 1e-4);
    }
}

#[test]
fn dense_up_clamped_relu2_matches_portable_oracle() {
    const M: usize = 3;
    const H: usize = 64;
    const N: usize = 64;
    let activation = clamped_relu2_code(bf16_bits(7.0));

    // Scale weights so pre-activations span [-15, +20], exercising both ReLU zeroing and cap=7 tanh saturation.
    let residual = pattern(M * H, 401, 2.0);
    let norm = pattern(H, 402, 0.2).into_iter().map(|v| v + 1.0).collect::<Vec<_>>();
    let up_w = pattern(N * H, 403, 1.5);
    let out_rows = vec![0i32, 1, 2];

    let oracle = interpret(
        "dense_up",
        &[("A", DType::BF16), ("NW", DType::F32), ("UW", DType::BF16)],
        vec![
            OracleArg::F32Tensor(vec![M, H], residual.clone()),
            OracleArg::F32Tensor(vec![H], norm.clone()),
            OracleArg::Bf16Tensor(vec![N, H], up_w.clone()),
            OracleArg::I32Tensor(vec![M], out_rows.clone()),
            OracleArg::F32(1e-6),
            OracleArg::I32(activation),
            OracleArg::F32Tensor(vec![1], vec![1.0]),
        ],
    );

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let spec = if is_cpu(&device) {
            NativeSpecialization::new().with_static("US", 1)
        } else {
            NativeSpecialization::new()
                .with_static("H", H as u64)
                .with_static("F", N as u64)
                .with_static("US", 1)
        };
        let kernel = declared::prepared(
            &device,
            &dense_up::native_entry_with(dense_up::Elements {
                A: Element::bf16(),
                NW: Element::f32(),
                UW: Element::bf16(),
            }),
            &spec,
        )
        .unwrap();
        let out = kernel
            .call(
                &charges,
                dense_up::Args {
                    residual: &f32_tensor(&device, &[M as u64, H as u64], &residual),
                    norm: &f32_tensor(&device, &[H as u64], &norm),
                    up_weight: &bf16_tensor(&device, &[N as u64, H as u64], &up_w),
                    out_rows: &i32_tensor(&device, &[M as u64], &out_rows),
                    eps: 1e-6,
                    activation,
                    up_scale: &f32_tensor(&device, &[1], &[1.0]),
                },
            )
            .unwrap();
        let actual = read_bf16(&out.value);
        // Clamped output must never exceed cap^2 = 49.0 (allowing bf16 rounding)
        assert!(actual.iter().all(|&v| v >= 0.0 && v <= 49.5));
        assert_close(
            &format!("dense_up clamped_relu2 {:?}", device.backend()),
            &actual,
            &oracle[0],
            0.25,
            2e-2,
        );
    }
}

#[test]
fn vision_attention_pixtral_interleaved_rope_matches_portable_oracle() {
    const M: usize = 6;
    const KV: usize = 2;
    const G: usize = 2;
    const P: usize = 16; // head width = 64
    let w = 4 * P;
    let neg_log_base = -(10000.0f32.ln());
    let pos_log_base = 10000.0f32.ln();

    let query = pattern(M * KV * G * w, 501, 0.7);
    let key = pattern(M * KV * w, 502, 0.7);
    let value = pattern(M * KV * w, 503, 0.7);
    let coords = vec![0i32, 0, 0, 1, 0, 2, 1, 0, 1, 1, 1, 2];
    let spans = vec![0i32, M as i32].repeat(M);

    let run_oracle = |lb: f32| {
        interpret(
            "vision_attention",
            &[("A", DType::F16)],
            vec![
                OracleArg::F16Tensor(vec![M, KV * G, w], query.clone()),
                OracleArg::F16Tensor(vec![M, KV, w], key.clone()),
                OracleArg::F16Tensor(vec![M, KV, w], value.clone()),
                OracleArg::F32Tensor(vec![0, w], vec![]),
                OracleArg::F32Tensor(vec![0, w], vec![]),
                OracleArg::F32Tensor(vec![0, w], vec![]),
                OracleArg::I32Tensor(vec![M, 2], coords.clone()),
                OracleArg::I32Tensor(vec![1, M, 2], spans.clone()),
                OracleArg::F32(lb),
                OracleArg::F32(1e-6),
                OracleArg::I32(0),
            ],
        )[0]
        .clone()
    };
    let oracle_pixtral = run_oracle(neg_log_base);
    let oracle_standard = run_oracle(pos_log_base);
    // Sanity check: Pixtral interleaved w-axis RoPE actually differs from standard 2D RoPE.
    let diff: f32 = oracle_pixtral
        .iter()
        .zip(&oracle_standard)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(diff > 1e-3, "expected interleaved w-axis RoPE to differ from standard (diff={diff})");

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let spec = spec_on(
            &device,
            &[
                ("KV", KV as u64),
                ("G", G as u64),
                ("P", P as u64),
                ("NQ", 0),
                ("NV", 0),
                ("WS", 1),
            ],
        );
        let kernel = declared::prepared(
            &device,
            &vision_attention::native_entry_with(vision_attention::Elements { A: Element::f16() }),
            &spec,
        )
        .unwrap();
        let empty_norm = f32_tensor(&device, &[0, w as u64], &[]);
        let out = kernel
            .call(
                &charges,
                vision_attention::Args {
                    query: &f16_tensor(&device, &[M as u64, (KV * G) as u64, w as u64], &query),
                    key: &f16_tensor(&device, &[M as u64, KV as u64, w as u64], &key),
                    value: &f16_tensor(&device, &[M as u64, KV as u64, w as u64], &value),
                    query_norm: &empty_norm,
                    key_norm: &empty_norm,
                    value_norm: &empty_norm,
                    coordinates: &i32_tensor(&device, &[M as u64, 2], &coords),
                    spans: &i32_tensor(&device, &[1, M as u64, 2], &spans),
                    log_base: neg_log_base,
                    epsilon: 1e-6,
                    unit_scale: 0,
                },
            )
            .unwrap();
        assert_close(
            &format!("vision_attention pixtral {:?}", device.backend()),
            &read_f16(&out.value),
            &oracle_pixtral,
            2e-2,
            2e-2,
        );
    }
}
