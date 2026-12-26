//! One actual Qwen3.5-4B block-zero recurrent path, independent CPU GGUF fixture.
//! Run only with MAGNITUDE_REAL_RECURRENT_FIXTURE set to its generated directory.

mod common;
mod declared;

use magnitude_kernels::{attention_output, gated_delta_project, gated_delta_step, repack_weight};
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
    declared::prepared(
        device,
        &repack_weight::native_entry_with(repack_weight::Elements {
            E: source_element,
            U: resident_element,
        }),
        &seismic::NativeSpecialization::new(),
    )
    .unwrap()
    .call(&charges, repack_weight::Args { source: &input })
    .unwrap()
    .value
    .reshape(shape)
    .unwrap()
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

/// The step's specialization at the 4B geometry: the statics and 32 state
/// rows per threadgroup on Metal, 32 state rows per work item on the CPU.
fn step_specialization(device: &Device) -> seismic::NativeSpecialization {
    let rows = seismic::NativeSpecialization::new().with_param("ROWS", 32);
    if device.backend() == BackendName::Cpu {
        return rows;
    }
    rows.with_static("NK", 16)
        .with_static("NV", 32)
        .with_static("W", 128)
        .with_static("C", 4)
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
    let indices = |shape: &[u64], values: &[i32]| {
        Tensor::from_host(
            &charges,
            Element::i32(),
            shape,
            &values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    let segments = indices(&[2, 2], &[0, 1, 1, 1]);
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
        ]);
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

    let projection = declared::prepared(
        &device,
        &gated_delta_project::native_entry_with(gated_delta_project::Elements {
            NW: f32e,
            QW: q5,
            GW: q4,
            AW: q8,
            BW: q8,
            A: bf16,
        }),
        &seismic::NativeSpecialization::new(),
    )
    .unwrap()
    .call(&charges, gated_delta_project::Args {
        hidden: &hidden,
        input_norm: &norm,
        qkv_weight: &qkv,
        gate_weight: &gate,
        alpha_weight: &alpha,
        beta_weight: &beta,
        epsilon: 1e-6,
        qkv_scale: &f32_tensor(device, &[0], &[]),
        gate_scale: &f32_tensor(device, &[0], &[]),
        qkv_bound: &f32_tensor(device, &[0], &[]),
        gate_bound: &f32_tensor(device, &[0], &[]),
        rht: &indices(&[0, 0, 0], &[]),
    })
    .unwrap()
    .value;
    report(path, "projection", read_bf16(&projection));

    // The step publishes the gated rows; its raw outputs are internal.
    let gated = declared::prepared(
        &device,
        &gated_delta_step::native_entry_with(gated_delta_step::Elements { RN: f32e, A: bf16 }),
        &step_specialization(device),
    )
    .unwrap()
    .call(&charges, gated_delta_step::Args {
        projection: &projection,
        convolution: &convolution,
        rate: &rate,
        time_bias: &time_bias,
        recurrent_norm: &recurrent_norm,
        segments: &segments,
        stop: &indices(&[1], &[1]),
        previous_bank: &indices(&[1], &[0]),
        previous_tape: &indices(&[1], &[0]),
        following_bank: &indices(&[1], &[1]),
        window: &mut window,
        delta: &mut delta,
        tape: &mut tape,
        norm_epsilon: 128e-6,
        epsilon: 1e-6,
        grouped: false,
        gate_function: 0,
        slab_banks: 2,
    })
    .unwrap()
    .value;
    report(path, "delta", read_f32(&delta.slice_leading(1, 2).unwrap()));
    let projected = declared::prepared(
        &device,
        &attention_output::native_entry_with(attention_output::Elements { OW: q5, A: bf16 }),
        &seismic::NativeSpecialization::new(),
    )
    .unwrap()
    .call(&charges, attention_output::Args {
        hidden: &hidden,
        inject: &no_inject(&device, hidden.extents()[0]),
        gated: &gated,
        output_weight: &output,
        unrounded: 0,
        output_scale: &f32_tensor(device, &[0], &[]),
        output_bound: &f32_tensor(device, &[0], &[]),
        rht: &indices(&[0, 0], &[]),
    })
    .unwrap()
    .value;
    report(path, "output", read_f32(&projected));
}

/// The inject port of a single residual stream: no columns.
fn no_inject(device: &seismic::Device, rows: u64) -> seismic::Tensor {
    seismic::Tensor::zeros(&seismic::Charges::tally(device), seismic::Element::f32(), &[rows, 0]).unwrap()
}
