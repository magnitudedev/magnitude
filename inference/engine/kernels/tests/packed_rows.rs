mod common;
#[path = "common/tensors.rs"]
mod tensors;
use magnitude_kernels::entries::{
    attention_output, gated_delta, gated_delta_project, repack_weight,
};
use seismic::kernel::{CertifiedTensor, KernelEntry, RowRegime};
use seismic::{Device, Element, Tensor};

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn packed_stages_accept_repacked_q8_weights_and_bf16_activations() {
    for device in seismic_native_tests::devices(&[
        seismic::BackendName::Metal,
        seismic::BackendName::Cuda,
        seismic::BackendName::Vulkan,
        seismic::BackendName::Cpu,
    ]) {
        packed_stages_on(&device);
    }
}

fn packed_stages_on(device: &seismic::Device) {
    let hidden_values = (0..HIDDEN)
        .map(|i| i as f32 / HIDDEN as f32 + 0.25)
        .collect::<Vec<_>>();
    let (gated, recurrent) = recurrent_step(device, &hidden_values, false, false);
    assert!(gated
        .read_to_host()
        .unwrap()
        .chunks_exact(2)
        .all(|b| u16::from_le_bytes(b.try_into().unwrap()) & 0x7fff == 0));
    assert_close(&read_f32(&recurrent), &hidden_values);
}

/// Compare a dependent pair in a single ordered batch with standalone calls.
/// The intermediate as well as the final projection must match bit for bit.
#[test]
fn cpu_output_reads_the_gated_row_the_recurrent_step_emits() {
    let Some(device) = seismic_native_tests::fresh_device(seismic::BackendName::Cpu) else {
        return;
    };
    let hidden = pattern(HIDDEN as usize, 1);
    let run = |batch| {
        let (gated, out) = recurrent_step(&device, &hidden, true, batch);
        (gated.read_to_host().unwrap(), out.read_to_host().unwrap())
    };
    let alone = run(false);
    assert!(alone
        .0
        .chunks_exact(2)
        .any(|b| u16::from_le_bytes(b.try_into().unwrap()) & 0x7fff != 0));
    assert_ne!(alone.1, f32_bytes(&hidden));
    assert_eq!(run(true), alone);
}

fn pattern(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 37 + seed * 11) % 64) as f32 / 32.0 - 1.0)
        .collect()
}

fn recurrent_step(
    device: &Device,
    hidden_values: &[f32],
    nonzero: bool,
    batch: bool,
) -> (Tensor, Tensor) {
    let charges = seismic::Charges::tally(device);
    let q8 = q8_element(device);
    let bf16 = Element::bf16();
    let eps = 1e-5;
    let channels = (2 * KEYS + VALUES) * WIDTH;
    let weight = |shape: &[u64], seed: usize| {
        if nonzero {
            q8_weight(device, shape, 1.0 / 64.0, |idx| {
                (((idx + seed) * 29 + 7) % 61) as i8 - 30
            })
        } else {
            q8_weight(device, shape, 1.0, |_| 0)
        }
    };
    let params = |shape: &[u64], seed: usize| {
        let count = shape.iter().product::<u64>() as usize;
        let vals = if nonzero {
            pattern(count, seed)
        } else {
            vec![0.0; count]
        };
        tensor(device, shape, &vals)
    };
    let hidden = tensor(device, &[1, HIDDEN], hidden_values);
    let norm = bf16_tensor(device, &[HIDDEN], &vec![1.0; HIDDEN as usize]);
    let recurrent_norm = bf16_tensor(
        device,
        &[WIDTH],
        &(0..WIDTH)
            .map(|i| if nonzero { 1.0 + i as f32 / 64.0 } else { 1.0 })
            .collect::<Vec<_>>(),
    );
    let convolution = params(&[channels, 2], 2);
    let rate = params(&[VALUES], 3);
    let time_bias = params(&[VALUES], 4);
    let output_weight = weight(&[HIDDEN, VALUES * WIDTH], 5);
    let mut projection =
        Tensor::zeros(&charges, bf16, &[1, channels + VALUES * WIDTH + 2 * VALUES]).unwrap();
    device
        .prepare_kernel_with_regime::<gated_delta_project::Entry>(
            &gated_delta_project::Spec {
                a: bf16,
                nw: bf16,
                qw: q8,
                gw: q8,
                aw: q8,
                bw: q8,
                has_input_norm: true,
                has_qkv_bound: false,
                has_gate_bound: false,
                precision: Default::default(),
            },
            RowRegime::Decode,
        )
        .unwrap()
        .dispatch_with_dims(
            &gated_delta_project::Args {
                hidden: &hidden.reshape(&[1, 1, HIDDEN]).unwrap(),
                input_norm: Some(&norm),
                qkv_weight: &weight(&[channels, HIDDEN], 1),
                gate_weight: &weight(&[VALUES * WIDTH, HIDDEN], 2),
                alpha_weight: &weight(&[VALUES, HIDDEN], 3),
                beta_weight: &weight(&[VALUES, HIDDEN], 4),
                eps,
                qkv_bound: None,
                gate_bound: None,
                out: &mut projection,
            },
            &Default::default(),
            &[("NK", KEYS), ("NV", VALUES), ("W", WIDTH)],
        )
        .unwrap();
    let step = device
        .prepare_kernel_with_regime::<gated_delta::Entry>(
            &gated_delta::Spec {
                a: bf16,
                rn: bf16,
                grouped: true,
                gate_fn: gated_delta::GateFunction::Silu,
                precision: Default::default(),
            },
            RowRegime::Decode,
        )
        .unwrap();
    let output = device
        .prepare_kernel_with_regime::<attention_output::Entry>(
            &attention_output::Spec {
                a: bf16,
                ow: q8,
                unrounded: false,
                has_output_scale: false,
                has_output_bound: false,
                precision: Default::default(),
            },
            RowRegime::Decode,
        )
        .unwrap();
    let mut state = RecurrentState::new(device);
    let mut gated = Tensor::zeros(&charges, bf16, &[1, VALUES, WIDTH]).unwrap();
    let mut out = Tensor::zeros(&charges, Element::f32(), &[1, HIDDEN]).unwrap();
    let segments =
        Tensor::from_host(&charges, Element::u64(), &[1], &(1u64 << 32).to_le_bytes()).unwrap();
    let zero = tensors::u32_tensor(device, &[1], &[0]);
    let one = tensors::u32_tensor(device, &[1], &[1]);
    let mut pending = batch.then(|| device.batch());
    let args = gated_delta::Args {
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
        window: &mut state.window,
        delta: &mut state.delta,
        tape: &mut state.tape,
        norm_eps: eps,
        eps,
        slab_banks: 2,
        out: &mut gated,
    };
    if let Some(batch) = &mut pending {
        let mut encoded = gated_delta::Entry::bind_args(&args, None);
        encoded.push_dim("NK", KEYS);
        batch
            .enqueue_encoded(&step.bind_encoded(&encoded).unwrap(), &encoded)
            .unwrap();
    } else {
        step.dispatch_with_dims(&args, &Default::default(), &[("NK", KEYS)])
            .unwrap();
    }
    let args = attention_output::Args {
        hidden: &hidden,
        gated: &gated,
        output_weight: &output_weight,
        output_scale: None,
        output_bound: None,
        out: &mut out,
    };
    if let Some(mut batch) = pending {
        batch.enqueue(&output, &args, &Default::default()).unwrap();
        batch.submit_with_charges(&charges).unwrap().wait().unwrap();
    } else {
        output.dispatch_in_place(&args).unwrap();
    }
    (gated, out)
}

/// A two-bank recurrent state arena (bank 0 read, bank 1 published) with one
/// tape row (u [NV, W] | k [NK, W] | d [NV]), for a two-tap convolution,
/// zero throughout.
struct RecurrentState {
    _slabs: seismic::SlabTensor,
    window: seismic::Tensor,
    delta: seismic::Tensor,
    tape: seismic::Tensor,
}

impl RecurrentState {
    fn new(device: &seismic::Device) -> Self {
        let (width, keys, values) = (WIDTH as usize, KEYS as usize, VALUES as usize);
        let channels = (2 * keys + values) * width;
        let regions = vec![
            seismic::SlabRegion {
                element: seismic::Element::bf16(),
                row_shape: vec![2, channels as u64],
            },
            seismic::SlabRegion {
                element: seismic::Element::f32(),
                row_shape: vec![VALUES, WIDTH, WIDTH],
            },
            seismic::SlabRegion {
                element: seismic::Element::f32(),
                row_shape: vec![1, ((values + keys) * width + values) as u64],
            },
        ];
        let slabs = crate::common::slab_tensor(device, 2, 2, &regions);
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        Self {
            window: slabs.logical_region(0).unwrap(),
            delta: slabs.logical_region(1).unwrap(),
            tape: slabs.logical_region(2).unwrap(),
            _slabs: slabs,
        }
    }
}

/// The element `device`'s kernels read Q8 weights as (`q8g32s` in its
/// resident layout).
fn q8_element(device: &seismic::Device) -> seismic::Element {
    seismic::Element::stored("q8g32s", device.backend().resident_layout()).unwrap()
}

/// A `shape` Q8 weight in `device`'s resident form, repacked from GGUF
/// Q8_0 blocks of scale `scale` whose value `index` is `code(index)`.
fn q8_weight(
    device: &seismic::Device,
    shape: &[u64],
    scale: f32,
    code: impl Fn(usize) -> i8,
) -> seismic::Tensor {
    let charges = seismic::Charges::tally(device);
    let q8_external = seismic::Element::named("gguf_q8_0").unwrap();
    let values = shape.iter().product::<u64>() as usize;
    assert_eq!(values % 32, 0);
    let mut bytes = Vec::with_capacity(values / 32 * 34);
    for block in 0..values / 32 {
        bytes.extend_from_slice(&seismic_lang::registry::f16_bits(scale).to_le_bytes());
        bytes.extend((0..32).map(|value| code(block * 32 + value) as u8));
    }
    let external =
        seismic::Tensor::from_host(&charges, q8_external, &[1, shape[0], shape[1]], &bytes)
            .unwrap();
    let resident = q8_element(device);
    let mut dst = Tensor::zeros(&charges, resident, external.extents()).unwrap();
    device
        .prepare_kernel::<repack_weight::Entry>(&repack_weight::Spec {
            e: q8_external,
            u: resident,
            precision: Default::default(),
        })
        .unwrap()
        .dispatch_in_place(&repack_weight::Args {
            source: &external,
            destination: &mut dst,
        })
        .unwrap();
    dst.reshape(shape).unwrap()
}

/// The test's geometry: `H`, `W`, `NK` and `NV`.
const HIDDEN: u64 = 64;
const WIDTH: u64 = 32;
const KEYS: u64 = 1;
const VALUES: u64 = 4;

fn tensor(device: &seismic::Device, shape: &[u64], values: &[f32]) -> seismic::Tensor {
    let charges = seismic::Charges::tally(device);
    seismic::Tensor::from_host(&charges, seismic::Element::f32(), shape, &f32_bytes(values))
        .unwrap()
}

/// `values` rounded to BF16 by truncation.
fn bf16_tensor(device: &seismic::Device, shape: &[u64], values: &[f32]) -> seismic::Tensor {
    let charges = seismic::Charges::tally(device);
    let bytes = values
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect::<Vec<_>>();
    seismic::Tensor::from_host(&charges, seismic::Element::bf16(), shape, &bytes).unwrap()
}

fn read_f32(tensor: &seismic::Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 3e-5,
            "{index}: {actual} != {expected}"
        );
    }
}

#[test]
fn packed_entries_are_the_only_generated_target_surface() {
    assert_eq!(
        gated_delta_project::Entry::ENTRY_NAME,
        "gated_delta_project"
    );
    assert_eq!(gated_delta::Entry::ENTRY_NAME, "gated_delta");
    let sources = [
        gated_delta::Entry::SOURCE_MODULE,
        include_str!("../computations/target.seismic"),
        include_str!("../computations/feed_forward.seismic"),
        include_str!("../computations/dense.seismic"),
        include_str!("../computations/short_conv.seismic"),
        include_str!("../computations/per_layer_gate.seismic"),
        include_str!("../computations/routed.seismic"),
    ]
    .concat();
    for obsolete in [
        "qwen_append_rows",
        "gated_attention_sequence",
        "gated_delta_sequence",
        "fn gated_delta_chunk<",
        "fn gated_delta_step<",
        "dense_suffix",
        "routed_suffix",
        "fn route_topk",
        "fn routed_input",
    ] {
        assert!(
            !sources.contains(obsolete),
            "obsolete generated entry {obsolete}"
        );
    }
}
