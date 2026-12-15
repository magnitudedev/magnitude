//! One actual Qwen3.5-4B block-zero recurrent path, independent CPU GGUF fixture.
//! Run only with MAGNITUDE_REAL_RECURRENT_FIXTURE set to its generated directory.

mod common;
use seismic::{
    PrecisionContract,
    kernel::{CertifiedTensor, RowRegime},
};

use magnitude_kernels::entries::{
    attention_output, gated_delta, gated_delta_project, repack_weight,
};
use seismic::{BackendName, Device, Element, SlabRegion, Tensor};
use std::{fs, path::Path};

fn bytes(path: &Path, name: &str, extension: &str) -> Vec<u8> {
    fs::read(path.join(format!("{name}.{extension}"))).unwrap()
}

fn expected(path: &Path, name: &str) -> Vec<f32> {
    bytes(path, name, "f32")
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn f32_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    Tensor::from_host(
        &seismic::Charges::tally(device),
        Element::f32(),
        shape,
        &values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

fn bf16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    Tensor::from_host(
        &seismic::Charges::tally(device),
        Element::bf16(),
        shape,
        &values
            .iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

fn repacked(
    device: &Device,
    path: &Path,
    name: &str,
    source: &str,
    resident: &str,
    shape: &[u64],
) -> Tensor {
    let charges = seismic::Charges::tally(device);
    let source_element = Element::named(source).unwrap();
    let resident_element = Element::named(resident).unwrap();
    let wire = bytes(path, name, "wire");
    let logical = shape.iter().product::<u64>();
    let input = Tensor::from_host(&charges, source_element, &[1, 1, logical], &wire).unwrap();
    let mut destination = Tensor::zeros(&charges, resident_element, &[1, 1, logical]).unwrap();
    device
        .prepare_kernel::<repack_weight::Entry>(&repack_weight::Spec {
            e: source_element,
            u: resident_element,
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_in_place(&repack_weight::Args {
            source: &input,
            destination: &mut destination,
        })
        .unwrap();
    destination.reshape(shape).unwrap()
}

fn read_f32(actual: &Tensor) -> Vec<f32> {
    actual
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn read_bf16(actual: &Tensor) -> Vec<f32> {
    actual
        .read_to_host()
        .unwrap()
        .chunks_exact(2)
        .map(|word| f32::from_bits(u32::from(u16::from_le_bytes(word.try_into().unwrap())) << 16))
        .collect()
}

fn report(path: &Path, label: &str, actual: Vec<f32>) {
    let current = expected(path, &format!("{label}_v4"));
    let reference = expected(path, &format!("{label}_v3"));
    assert_eq!(actual.len(), current.len(), "{label} shape");
    assert_eq!(actual.len(), reference.len(), "{label} reference shape");
    for (name, target) in [("current", current), ("reference", reference)] {
        let max = actual
            .iter()
            .zip(&target)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rms = (actual
            .iter()
            .zip(&target)
            .map(|(a, b)| (a - b).powi(2) as f64)
            .sum::<f64>()
            / actual.len() as f64)
            .sqrt();
        let different = actual
            .iter()
            .zip(&target)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "{label} vs {name}: n={} max_abs={max:.8} rms={rms:.8} bits_different={different}",
            actual.len()
        );
        if name == "reference" {
            // The independent CPU fixture uses ordered GGUF dequantization and
            // BF16 publication. Metal's parallel reductions can cross a BF16
            // rounding boundary; the oracle bounds that effect at each stage.
            let (max_limit, rms_limit) = match label {
                "projection" => (0.0625, 0.0010),
                "delta" => (0.003, 0.00001),
                "output" => (0.001, 0.00015),
                _ => panic!("unexpected recurrent stage {label}"),
            };
            assert!(
                max <= max_limit && rms <= rms_limit,
                "{label} departs from CPU BF16 reference: max={max}, rms={rms}"
            );
        }
    }
}

/// Metal and the CPU device; a requested one alone
/// ([`seismic_native_tests::devices`]).
fn devices() -> Vec<Device> {
    seismic_native_tests::devices(&[BackendName::Metal, BackendName::Cpu])
}

#[test]
#[cfg(target_os = "macos")]
fn actual_4b_recurrent_stage_boundaries_vs_cpu_gguf() {
    let Ok(path) = std::env::var("MAGNITUDE_REAL_RECURRENT_FIXTURE") else {
        eprintln!("real GGUF fixture absent; set MAGNITUDE_REAL_RECURRENT_FIXTURE to run oracle");
        return;
    };
    for device in devices() {
        actual_4b_recurrent_stage_boundaries_vs_cpu_gguf_on(&device, Path::new(&path));
    }
}

fn actual_4b_recurrent_stage_boundaries_vs_cpu_gguf_on(device: &Device, path: &Path) {
    let charges = seismic::Charges::tally(device);
    println!("{}:", device.backend().as_str());
    let f32e = Element::f32();
    let bf16 = Element::bf16();
    let q5 = Element::named("q5k").unwrap();
    let q4 = Element::named("q4k").unwrap();
    let q8 = Element::named("q8g32s").unwrap();
    let hidden = f32_tensor(&device, &[1, 2560], &expected(path, "hidden"));
    let norm = f32_tensor(&device, &[2560], &expected(path, "norm"));
    let qkv = repacked(&device, path, "qkv", "gguf_q5_k", "q5k", &[8192, 2560]);
    let gate = repacked(&device, path, "gate", "gguf_q4_k", "q4k", &[4096, 2560]);
    let alpha = repacked(&device, path, "alpha", "gguf_q8_0", "q8g32s", &[32, 2560]);
    let beta = repacked(&device, path, "beta", "gguf_q8_0", "q8g32s", &[32, 2560]);
    let output = repacked(&device, path, "output", "gguf_q5_k", "q5k", &[2560, 4096]);
    let convolution = f32_tensor(&device, &[8192, 4], &expected(path, "convolution"));
    let rate = f32_tensor(&device, &[32], &expected(path, "rate"));
    let time_bias = f32_tensor(&device, &[32], &expected(path, "time_bias"));
    let recurrent_norm = f32_tensor(&device, &[128], &expected(path, "recurrent_norm"));
    let indices = |shape: &[u64], values: &[u32]| {
        Tensor::from_host(
            &charges,
            Element::u32(),
            shape,
            &values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    let segments =
        Tensor::from_host(&charges, Element::u64(), &[1], &(1u64 << 32).to_le_bytes()).unwrap();
    // Bank 0 is the zero seed the advance reads; bank 1 is its successor.
    // One tape row per bank: the window holds C - 1 + 1 rows.
    let tape_row = (32 + 16) * 128 + 32;
    let slabs = crate::common::slab_tensor(
        &device,
        2,
        2,
        &vec![
            SlabRegion {
                element: Element::bf16(),
                row_shape: vec![4, 8192],
            },
            SlabRegion {
                element: Element::f32(),
                row_shape: vec![32, 128, 128],
            },
            SlabRegion {
                element: Element::f32(),
                row_shape: vec![1, tape_row as u64],
            },
        ],
    );
    slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
    for (region, bytes) in [
        vec![0u8; 2 * 4 * 8192 * 2],
        vec![0u8; 2 * 32 * 128 * 128 * 4],
        vec![0u8; 2 * tape_row * 4],
    ]
    .into_iter()
    .enumerate()
    {
        slabs
            .region_rows(region, 0, 2)
            .unwrap()
            .write_from_host(&bytes)
            .unwrap();
    }
    let mut window = slabs.logical_region(0).unwrap();
    let mut delta = slabs.logical_region(1).unwrap();
    let mut tape = slabs.logical_region(2).unwrap();

    let mut projection = Tensor::zeros(&charges, bf16, &[1, 8192 + 4096 + 64]).unwrap();
    device
        .prepare_kernel_with_regime::<gated_delta_project::Entry>(
            &gated_delta_project::Spec {
                a: bf16,
                nw: f32e,
                qw: q5,
                gw: q4,
                aw: q8,
                bw: q8,
                has_input_norm: true,
                has_qkv_bound: false,
                has_gate_bound: false,
                precision: PrecisionContract::Exact,
            },
            RowRegime::Decode,
        )
        .unwrap()
        .dispatch_with_dims(
            &gated_delta_project::Args {
                hidden: &hidden.reshape(&[1, 1, 2560]).unwrap(),
                input_norm: Some(&norm),
                qkv_weight: &qkv,
                gate_weight: &gate,
                alpha_weight: &alpha,
                beta_weight: &beta,
                eps: 1e-6,
                qkv_bound: None,
                gate_bound: None,
                out: &mut projection,
            },
            &gated_delta_project::OutputArgs::default(),
            &[("NK", 16), ("NV", 32), ("W", 128)],
        )
        .unwrap();
    report(path, "projection", read_bf16(&projection));
    let mut gated = Tensor::zeros(&charges, bf16, &[1, 32, 128]).unwrap();
    let zero = indices(&[1], &[0]);
    let one = indices(&[1], &[1]);
    device
        .prepare_kernel_with_regime::<gated_delta::Entry>(
            &gated_delta::Spec {
                a: bf16,
                rn: f32e,
                grouped: false,
                gate_fn: gated_delta::GateFunction::Silu,
                precision: PrecisionContract::Exact,
            },
            RowRegime::Decode,
        )
        .unwrap()
        .dispatch_with_dims(
            &gated_delta::Args {
                projection: &projection,
                convolution: &convolution,
                rate: &rate,
                time_bias: &time_bias,
                recurrent_norm: &recurrent_norm,
                segments: CertifiedTensor::host(&segments),
                stop: CertifiedTensor::host(&one),
                previous_bank: CertifiedTensor::host(&zero),
                previous_tape: CertifiedTensor::host(&zero),
                following_bank: CertifiedTensor::host(&one),
                window: &mut window,
                delta: &mut delta,
                tape: &mut tape,
                norm_eps: 128e-6,
                eps: 1e-6,
                slab_banks: 2,
                out: &mut gated,
            },
            &gated_delta::OutputArgs::default(),
            &[("NK", 16)],
        )
        .unwrap();
    report(path, "delta", read_f32(&delta.slice_leading(1, 2).unwrap()));
    let mut projected = Tensor::zeros(&charges, f32e, &[1, 2560]).unwrap();
    device
        .prepare_kernel_with_regime::<attention_output::Entry>(
            &attention_output::Spec {
                a: bf16,
                ow: q5,
                unrounded: false,
                has_output_scale: false,
                has_output_bound: false,
                precision: PrecisionContract::Exact,
            },
            RowRegime::Decode,
        )
        .unwrap()
        .dispatch_in_place(&attention_output::Args {
            hidden: &hidden,
            gated: &gated,
            output_weight: &output,
            output_scale: None,
            output_bound: None,
            out: &mut projected,
        })
        .unwrap();
    report(path, "output", read_f32(&projected));
}
